import argparse
import random

import gym
import d4rl
import neorl

import numpy as np
import torch


from models.nets import MLP
from models.actor_critic import ActorProb, Critic, Critic_V
from models.dist import TanhDiagGaussian
from models.dynamics_model import EnsembleDynamicsModel
from dynamics import EnsembleDynamics
from utils.scaler import StandardScaler
from utils.termination_fns import get_termination_fn
from utils.load_dataset import qlearning_dataset, load_neorl_dataset, normalize_rewards
from utils.buffer import ReplayBuffer
from utils.logger import Logger, make_log_dirs
from utils.policy_trainer import PolicyTrainer
from policies import MOBILEPolicy
from configs import loaded_args
from utils.critic_v_trainer import CriticVTrainer
from utils.model_data_generator import ModelDataGenerator


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo-name", type=str, default="mobile")
    parser.add_argument("--task", type=str, default="walker2d-medium-expert-v2")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-critic-v", type=bool, default=True, help="是否训练Critic_V网络")
    parser.add_argument("--load-critic-v-path", type=str, default="", help="预训练的Critic_V模型路径")
    parser.add_argument("--load-critic-v-model-path", type=str, default="", help="预训练的Critic_V_model路径")
    parser.add_argument("--critic-v-max-epochs", type=int, default=100, help="Critic_V训练的最大epoch数")

    known_args, _ = parser.parse_known_args()
    default_args = loaded_args[known_args.task]
    for arg_key, default_value in default_args.items():
        #print(arg_key, default_value)
        parser.add_argument(f'--{arg_key}', default=default_value, type=type(default_value))

    return parser.parse_args()


def train(args=get_args()):
    # create env and dataset
    assert args.domain in ["gym", "adroit", "neorl"]
    if args.domain == "neorl":
        task, version, data_type = tuple(args.task.split("-"))
        env = neorl.make(task+'-'+version)
        dataset = load_neorl_dataset(env, data_type)
    else:
        env = gym.make(args.task)
        dataset = qlearning_dataset(env)
    if args.norm_reward:
        # dataset = normalize_rewards(dataset)
        r_mean, r_std = dataset["rewards"].mean(), dataset["rewards"].std()
        dataset["rewards"] = (dataset["rewards"] - r_mean) / (r_std + 1e-3)

    args.obs_shape = env.observation_space.shape
    args.action_dim = np.prod(env.action_space.shape)
    args.max_action = env.action_space.high[0]

    # seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    env.seed(args.seed)

    # create policy model
    #hidden_dims = [256, 256]
    actor_backbone = MLP(input_dim=np.prod(args.obs_shape), hidden_dims=args.hidden_dims)
    dist = TanhDiagGaussian(
        #获取actor_backbone中的output_dim这个变量
        latent_dim=getattr(actor_backbone, "output_dim"),
        output_dim=args.action_dim,
        unbounded=True,
        conditioned_sigma=True
    )
    actor = ActorProb(actor_backbone, dist, args.device)
    actor_optim = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    critics = []
    for i in range(args.num_q_ensemble):
        critic_backbone = MLP(input_dim=np.prod(args.obs_shape) + args.action_dim, hidden_dims=args.hidden_dims)
        critics.append(Critic(critic_backbone, args.device))
    critics = torch.nn.ModuleList(critics)
    critics_optim = torch.optim.Adam(critics.parameters(), lr=args.critic_lr)

    #增加一个V critic集成网络，先用已有的离线数据拟合
    critics_V = []
    for i in range(args.num_q_ensemble):
        critic_V_backbone = MLP(input_dim=np.prod(args.obs_shape), hidden_dims=args.hidden_dims)
        critics_V.append(Critic_V(critic_V_backbone, args.device))
    critics_V = torch.nn.ModuleList(critics_V)
    critics_V_optim = torch.optim.Adam(critics_V.parameters(), lr=args.critic_lr)

    #增加一个V critic model集成网络，用模型生成的数据拟合
    critics_V_model = []
    for i in range(args.num_q_ensemble):
        critic_V_model_backbone = MLP(input_dim=np.prod(args.obs_shape), hidden_dims=args.hidden_dims)
        critics_V_model.append(Critic_V(critic_V_model_backbone, args.device))
    critics_V_model = torch.nn.ModuleList(critics_V_model)
    critics_V_model_optim = torch.optim.Adam(critics_V_model.parameters(), lr=args.critic_lr)

    #余弦退火调度器
    if args.lr_scheduler:
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(actor_optim, args.epoch)
    else:
        lr_scheduler = None
    #自动温度系数调整机制
    if args.auto_alpha:
        target_entropy = args.target_entropy if args.target_entropy \
            else -np.prod(env.action_space.shape)

        args.target_entropy = target_entropy

        log_alpha = torch.zeros(1, requires_grad=True, device=args.device)
        alpha_optim = torch.optim.Adam([log_alpha], lr=args.alpha_lr)
        alpha = (target_entropy, log_alpha, alpha_optim)
    else:
        alpha = args.alpha

    # create dynamics
    load_dynamics_model = True if args.load_dynamics_path else False
    #动态模型，预测r和s‘，和actor和critic的backbone不同，隐藏层参数不一样
    dynamics_model = EnsembleDynamicsModel(
        obs_dim=np.prod(args.obs_shape),
        action_dim=args.action_dim,
        hidden_dims=args.dynamics_hidden_dims,
        num_ensemble=args.n_ensemble,
        num_elites=args.n_elites,
        weight_decays=args.dynamics_weight_decay,
        device=args.device
    )
    dynamics_optim = torch.optim.Adam(
        dynamics_model.parameters(),
        lr=args.dynamics_lr
    )
    #归一化
    scaler = StandardScaler()
    #判断终止状态
    termination_fn = get_termination_fn(task=args.task)
    dynamics = EnsembleDynamics(
        dynamics_model,
        dynamics_optim,
        scaler,
        termination_fn
    )

    if args.load_dynamics_path:
        dynamics.load(args.load_dynamics_path)

    

    # create buffer
    real_buffer = ReplayBuffer(
        buffer_size=len(dataset["observations"]),
        obs_shape=args.obs_shape,
        obs_dtype=np.float32,
        action_dim=args.action_dim,
        action_dtype=np.float32,
        device=args.device
    )
    real_buffer.load_dataset(dataset)

    fake_buffer = ReplayBuffer(
        buffer_size=args.rollout_batch_size*args.rollout_length*args.model_retain_epochs,
        obs_shape=args.obs_shape,
        obs_dtype=np.float32,
        action_dim=args.action_dim,
        action_dtype=np.float32,
        device=args.device
    )

    # 创建model_buffer，容量与real_buffer相同
    model_buffer = ReplayBuffer(
        buffer_size=real_buffer._size,
        obs_shape=args.obs_shape,
        obs_dtype=np.float32,
        action_dim=args.action_dim,
        action_dtype=np.float32,
        device=args.device
    )


    # log
    log_dirs = make_log_dirs(
        args.task, args.algo_name, args.seed, vars(args),
        record_params=["penalty_coef", "rollout_length"]
    )
    # key: output file name, value: output handler type
    output_config = {
        "consoleout_backup": "stdout",
        "policy_training_progress": "csv",
        "dynamics_training_progress": "csv",
        "tb": "tensorboard"
    }
    logger = Logger(log_dirs, output_config)
    logger.log_hyperparameters(vars(args))

    # 训练或加载 Critic_V
    if args.load_critic_v_path:
        # 加载预训练的Critic_V模型
        critics_V.load_state_dict(torch.load(args.load_critic_v_path))
        # 冻结参数
        for param in critics_V.parameters():
            param.requires_grad = False
        critics_V.eval()
        logger.log(f"从 {args.load_critic_v_path} 加载预训练的Critic_V模型")
    elif args.train_critic_v:
        # 创建并训练Critic_V
        critic_v_trainer = CriticVTrainer(
            critics_V=critics_V,
            critics_V_optim=critics_V_optim,
            tau=args.tau,
            gamma=args.gamma,
            device=args.device,
            deterministic_backup=args.deterministic_backup,
            max_v_backup=args.max_q_backup,
            num_samples=args.num_samples,
            lr_scheduler=lr_scheduler
        )
        
        critic_v_trainer.train(
            real_buffer.sample_all(),
            logger,
            #max_epochs=args.critic_v_max_epochs,
            batch_size=args.batch_size,
            save_path=logger.model_dir
        )
        
        # 训练后冻结参数
        for param in critics_V.parameters():
            param.requires_grad = False
        critics_V.eval()
    

    # train dynamics_model
    if not load_dynamics_model:
        dynamics.train(
            real_buffer.sample_all(),
            logger,
            max_epochs_since_update=args.max_epochs_since_update,
            max_epochs=args.dynamics_max_epochs
        )


###########后面在critic_v_trainer里面或许可以加上一个标签（bool变量），来区分是离线数据还是模型生成数据拟合出来的V网络#########
####################不然模型的文件名一样，会覆盖######################
    # 使用环境模型生成数据(每一条数据是随机选择一个模型生成的，在实现rollout数据时，也是这样，或许需要改)
    model_data_generator = ModelDataGenerator(dynamics, logger)
    model_buffer = model_data_generator.generate_model_buffer_batched(real_buffer,model_buffer,args)  
    logger.log(f"Model buffer size: {model_buffer._size}")


     # 训练或加载 Critic_V_model(环境生成数据的V网络)
    if args.load_critic_v_model_path:
        # 加载预训练的Critic_V_model模型
        critics_V_model.load_state_dict(torch.load(args.load_critic_v_model_path))
        # 冻结参数
        for param in critics_V_model.parameters():
            param.requires_grad = False
        critics_V_model.eval()
        logger.log(f"从 {args.load_critic_v_model_path} 加载预训练的Critic_V_model模型")
    elif args.train_critic_v:
        # 创建并训练Critic_V_model
        critic_v_model_trainer = CriticVTrainer(
            critics_V=critics_V_model,
            critics_V_optim=critics_V_model_optim,
            tau=args.tau,
            gamma=args.gamma,
            device=args.device,
            deterministic_backup=args.deterministic_backup,
            max_v_backup=args.max_q_backup,
            num_samples=args.num_samples,
            lr_scheduler=lr_scheduler,
            ifmodel=True
        )
        
        critic_v_model_trainer.train(
            model_buffer.sample_all(),
            logger,
            #max_epochs=args.critic_v_max_epochs,
            batch_size=args.batch_size,
            save_path=logger.model_dir
        )
        # # 使用批量训练方式，避免显存爆炸
        # critic_v_model_trainer.train_with_batched_data(
        #     real_buffer=real_buffer,
        #     model_data_generator=model_data_generator,
        #     args=args,
        #     logger=logger,
        #     max_epochs=args.critic_v_max_epochs if hasattr(args, 'critic_v_max_epochs') else 200,
        #     batch_size=args.batch_size,
        #     data_gen_batch_size=256,  # 可以根据显存大小调整
        #     save_path=logger.model_dir
        # )
        
        # 训练后冻结参数
        for param in critics_V_model.parameters():
            param.requires_grad = False
        critics_V_model.eval()


    # create policy
    policy = MOBILEPolicy(
        dynamics,
        actor,
        critics,
        actor_optim,
        critics_optim,
        critics_V=critics_V,
        critics_V_model=critics_V_model,
        tau=args.tau,
        gamma=args.gamma,
        alpha=alpha,
        penalty_coef=args.penalty_coef,
        num_samples=args.num_samples,
        deterministic_backup=args.deterministic_backup,
        max_q_backup=args.max_q_backup
    )


    # create policy trainer
    policy_trainer = PolicyTrainer(
        policy=policy,
        eval_env=env,
        real_buffer=real_buffer,
        fake_buffer=fake_buffer,
        logger=logger,
        rollout_setting=(args.rollout_freq, args.rollout_batch_size, args.rollout_length),
        epoch=args.epoch,
        step_per_epoch=args.step_per_epoch,
        batch_size=args.batch_size,
        real_ratio=args.real_ratio,
        eval_episodes=args.eval_episodes,
        lr_scheduler=lr_scheduler
    )   
    
    policy_trainer.train()


if __name__ == "__main__":
    train()