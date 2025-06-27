import numpy as np
from typing import Dict
from utils.buffer import ReplayBuffer
from utils.logger import Logger
from collections import defaultdict
import torch


class ModelDataGenerator:
    """使用训练好的环境模型生成数据的工具类"""   
    def __init__(self, dynamics, logger: Logger, num_samples: int = 10):
        """
        初始化模型数据生成器       
        Args:
            dynamics: 训练好的环境动力学模型
            logger: 日志记录器
        """
        self.dynamics = dynamics
        self.logger = logger
        self.num_samples = num_samples
        
    
    def generate_model_buffer(self, real_buffer: ReplayBuffer, model_buffer: ReplayBuffer, args) -> ReplayBuffer:
        """
        使用环境模型生成与real_buffer等量的新数据
        
        Args:
            real_buffer: 真实数据缓冲区
            args: 训练参数，包含obs_shape, action_dim等
            
        Returns:
            ReplayBuffer: 包含生成数据的缓冲区
        """
        
        self.logger.log("开始使用环境模型生成数据...")
        
        # 获取真实数据中的所有observations和actions
        real_data = real_buffer.sample_all()
        real_obs = real_data["observations"]
        real_actions = real_data["actions"]
        
        # 使用环境模型对每一个observation和action生成对应的数据
        next_obs, rewards, terminals, _ = self.dynamics.step(real_obs, real_actions)
        
        # 按照 policy_trainer.py 的方式组织数据
        rollout_transitions = {
            "obss": real_obs,
            "next_obss": next_obs,
            "actions": real_actions,
            "rewards": rewards,
            "terminals": terminals
        }
        
        # 使用解包方式添加数据，与 policy_trainer.py 保持一致
        model_buffer.add_batch(**rollout_transitions)
        
        self.logger.log(f"成功生成 {model_buffer._size} 条模拟数据")
        self.logger.log(f"Model buffer size: {model_buffer._size}")
        self.logger.log(f"Real buffer size: {real_buffer._size}")
        
        return model_buffer
    
    def generate_additional_data(self, real_buffer: ReplayBuffer, args, num_samples: int) -> ReplayBuffer:
        """
        生成指定数量的额外数据（可选功能）
        
        Args:
            real_buffer: 真实数据缓冲区
            args: 训练参数
            num_samples: 要生成的样本数量
            
        Returns:
            ReplayBuffer: 包含生成数据的缓冲区
        """
        model_buffer = ReplayBuffer(
            buffer_size=num_samples,
            obs_shape=args.obs_shape,
            obs_dtype=np.float32,
            action_dim=args.action_dim,
            action_dtype=np.float32,
            device=args.device
        )
        
        self.logger.log(f"开始生成 {num_samples} 条额外数据...")
        
        # 从real_buffer中随机采样作为起始状态
        real_data = real_buffer.sample_all()
        real_obs = real_data["observations"]
        real_actions = real_data["actions"]
        
        # 随机选择起始状态和动作
        indices = np.random.choice(len(real_obs), size=num_samples, replace=True)
        selected_obs = real_obs[indices]
        selected_actions = real_actions[indices]
        
        # 使用环境模型生成数据
        next_obs, rewards, terminals, _ = self.dynamics.step(selected_obs, selected_actions)
        
        # 按照 policy_trainer.py 的方式组织数据
        rollout_transitions = {
            "obss": selected_obs,
            "next_obss": next_obs,
            "actions": selected_actions,
            "rewards": rewards,
            "terminals": terminals
        }
        
        # 使用解包方式添加数据，与 policy_trainer.py 保持一致
        model_buffer.add_batch(**rollout_transitions)
        
        self.logger.log(f"成功生成 {model_buffer._size} 条额外数据")
        
        return model_buffer
    
    def generate_model_buffer_batched(self, real_buffer: ReplayBuffer, model_buffer: ReplayBuffer, args, batch_size: int = 256) -> ReplayBuffer:
        """
        批量生成模型数据，避免显存爆炸
        
        Args:
            real_buffer: 真实数据缓冲区
            model_buffer: 模型数据缓冲区
            args: 训练参数
            batch_size: 批量大小
            
        Returns:
            ReplayBuffer: 包含生成数据的缓冲区
        """
        self.logger.log(f"开始批量生成模型数据，批量大小: {batch_size}")
        
        # 获取真实数据
        real_data = real_buffer.sample_all()
        real_obs = real_data["observations"]
        real_actions = real_data["actions"]
        real_reward = real_data["rewards"]
        real_terminals = real_data["terminals"]
        
        total_samples = len(real_obs)
        generated_count = 0
        
        # 批量处理
        for i in range(0, total_samples, batch_size):
            end_idx = min(i + batch_size, total_samples)
            batch_obss = real_obs[i:end_idx]
            batch_actions = real_actions[i:end_idx]
            
            # # 转换为torch tensor
            # batch_obss = torch.tensor(batch_obss, dtype=torch.float32, device=self.dynamics.model.device)
            # batch_actions = torch.tensor(batch_actions, dtype=torch.float32, device=self.dynamics.model.device)
            
            # pred_next_obss = self.dynamics.predict_next_obs(batch_obss, batch_actions, self.num_samples)
            # ######num_samples采样次数，之后取平均； num_ensembles集成模型的个数，之后取标准差作为penalty
            # num_samples, num_ensembles, batch_size, obs_dim = pred_next_obss.shape
            # pred_next_obss = pred_next_obss.reshape(-1, obs_dim)
            # next_obss = pred_next_obss.mean(0).mean(0)

            next_obss, rewards, terminals, _ = self.dynamics.step(batch_obss, batch_actions)
            
            # 组织数据
            rollout_transitions = {
                "obss": batch_obss,
                "next_obss": next_obss,
                "actions": batch_actions,
                "rewards": rewards,
                "terminals": terminals
            }
            
            # 添加到buffer
            model_buffer.add_batch(**rollout_transitions)
            generated_count += len(batch_obss)
            
            if generated_count % (batch_size * 10) == 0:
                self.logger.log(f"已生成 {generated_count}/{total_samples} 条模拟数据")
        
        self.logger.log(f"批量生成完成，总共生成 {model_buffer._size} 条模拟数据")
        return model_buffer