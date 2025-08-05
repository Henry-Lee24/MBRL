import numpy as np
import torch
import torch.nn as nn
import gym

from torch.nn import functional as F
from typing import Dict, Union, Tuple
from copy import deepcopy
from collections import defaultdict
from policies import BasePolicy
from dynamics import BaseDynamics
from typing import Optional


class MOBILEPolicy(BasePolicy):
    """
    Model-Bellman Inconsistancy Penalized Offline Reinforcement Learning
    """

    def __init__(
        self,
        dynamics: BaseDynamics,
        actor: nn.Module,
        critics: nn.ModuleList,
        actor_optim: torch.optim.Optimizer,
        critics_optim: torch.optim.Optimizer,
        critics_V: Optional[nn.ModuleList] = None,
        critics_V_model: Optional[nn.ModuleList] = None,
        tau: float = 0.005,
        gamma: float  = 0.99,
        alpha: Union[float, Tuple[float, torch.Tensor, torch.optim.Optimizer]] = 0.2,
        penalty_coef: float = 0.3,
        num_samples: int = 10,
        deterministic_backup: bool = False,
        max_q_backup: bool = False
    ) -> None:

        super().__init__()
        self.dynamics = dynamics
        self.actor = actor
        self.critics = critics
        self.critics_old = deepcopy(critics)
        self.critics_old.eval()

        self.actor_optim = actor_optim
        self.critics_optim = critics_optim
        # 添加critics_V
        self.critics_V = critics_V
        if self.critics_V is not None:
            self.critics_V.eval()  # 设置为评估模式
        
        # 添加critics_V_model
        self.critics_V_model = critics_V_model
        if self.critics_V_model is not None:
            self.critics_V_model.eval()  # 设置为评估模式

        self._tau = tau
        self._gamma = gamma

        self._is_auto_alpha = False
        if isinstance(alpha, tuple):
            self._is_auto_alpha = True
            self._target_entropy, self._log_alpha, self.alpha_optim = alpha
            self._alpha = self._log_alpha.detach().exp()
        else:
            self._alpha = alpha
        #惩罚折扣因子
        self._penalty_coef = penalty_coef
        self._num_samples = num_samples
        self._deteterministic_backup = deterministic_backup
        self._max_q_backup = max_q_backup

    def train(self) -> None:
        self.actor.train()
        self.critics.train()

    def eval(self) -> None:
        self.actor.eval()
        self.critics.eval()

    def _sync_weight(self) -> None:
        for o, n in zip(self.critics_old.parameters(), self.critics.parameters()):
            o.data.copy_(o.data * (1.0 - self._tau) + n.data * self._tau)
    
    def actforward(
        self,
        obs: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dist = self.actor(obs)
        if deterministic:
            squashed_action, raw_action = dist.mode()
        else:
            squashed_action, raw_action = dist.rsample()
        log_prob = dist.log_prob(squashed_action, raw_action)
        return squashed_action, log_prob

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False
    ) -> np.ndarray:
        with torch.no_grad():
            action, _ = self.actforward(obs, deterministic)
        return action.cpu().numpy()
    
    def rollout(
        self,
        init_obss: np.ndarray,
        rollout_length: int
    ) -> Tuple[Dict[str, np.ndarray], Dict]:

        num_transitions = 0
        rewards_arr = np.array([])
        rollout_transitions = defaultdict(list)

        # rollout
        observations = init_obss
        for _ in range(rollout_length):
            actions = self.select_action(observations)
            next_observations, rewards, terminals, info = self.dynamics.step(observations, actions)

            rollout_transitions["obss"].append(observations)
            rollout_transitions["next_obss"].append(next_observations)
            rollout_transitions["actions"].append(actions)
            rollout_transitions["rewards"].append(rewards)
            rollout_transitions["terminals"].append(terminals)

            num_transitions += len(observations)
            rewards_arr = np.append(rewards_arr, rewards.flatten())

            nonterm_mask = (~terminals).flatten()
            if nonterm_mask.sum() == 0:
                break

            observations = next_observations[nonterm_mask]
        
        for k, v in rollout_transitions.items():
            rollout_transitions[k] = np.concatenate(v, axis=0)

        return rollout_transitions, \
            {"num_transitions": num_transitions, "reward_mean": rewards_arr.mean()}
    
    ############可能会有输入obss的归一化问题，后面需要注意################
    # 添加一个使用critics_V的方法
    @torch.no_grad()
    def get_state_value(self, obs: torch.Tensor) -> torch.Tensor:
        """
        使用预训练的critics_V获取状态值估计
        """
        if self.critics_V is None:
            raise ValueError("critics_V未提供")
        
        values = torch.cat([critic_v(obs) for critic_v in self.critics_V], 1)
        values = torch.min(values, 1)[0].reshape(-1, 1)
        return values

    # 添加一个使用critics_V_model的方法
    @torch.no_grad()
    def get_state_value_model(self, obs: torch.Tensor) -> torch.Tensor:
        """
        使用预训练的critics_V_model获取状态值估计
        """
        if self.critics_V_model is None:
            raise ValueError("critics_V_model未提供")

        values = torch.cat([critic_v_model(obs) for critic_v_model in self.critics_V_model], 1)
        values = torch.min(values, 1)[0].reshape(-1, 1)
        return values

    #可以改改这里的next_obss
    #compute U(s,a) in paper
    @ torch.no_grad()
    def compute_lcb(self, obss: torch.Tensor, actions: torch.Tensor, next_obss: torch.Tensor, print_penalty: bool=False):
        # 使用预训练的状态值函数计算penalty
        if self.critics_V is not None and self.critics_V_model is not None:
            # # compute next q std
            # pred_next_obss = self.dynamics.predict_next_obs(obss, actions, self._num_samples)
            # ######num_samples采样次数，之后取平均； num_ensembles集成模型的个数，之后取标准差作为penalty
            # num_samples, num_ensembles, batch_size, obs_dim = pred_next_obss.shape
            # pred_next_obss = pred_next_obss.reshape(-1, obs_dim)
            
            # 获取真实环境下的状态值估计
            v_real = self.get_state_value(next_obss)
            # 获取模型环境下的状态值估计  
            v_model = self.get_state_value_model(next_obss)
            # 计算差值作为penalty
            penalty = torch.abs(v_model - v_real) / (torch.abs(v_real) + 1e-8)
            #penalty = (v_model - v_real) / (torch.abs(v_real) + 1e-8)
            # if print_penalty:
            #     print(f"mvp_penalty_diff: {penalty.reshape(1,-1)}")
            # penalty = penalty**2
            # # 归一化penalty：计算平均值，然后除以平均值
            # penalty_mean = penalty.mean()
            # penalty = penalty / penalty_mean
            #penalty = (v_model - v_real)**2
           
            if print_penalty:
                print(f"v_real: {v_real.reshape(1,-1)}")
                print(f"v_model: {v_model.reshape(1,-1)}")
                print(f"mvp_penalty: {penalty.reshape(1,-1)}")
            return penalty
        else:
            # 如果没有预训练的状态值函数，使用原来的方法
            # compute next q std
            pred_next_obss = self.dynamics.predict_next_obs(obss, actions, self._num_samples)
            ######num_samples采样次数，之后取平均； num_ensembles集成模型的个数，之后取标准差作为penalty
            num_samples, num_ensembles, batch_size, obs_dim = pred_next_obss.shape
            pred_next_obss = pred_next_obss.reshape(-1, obs_dim)
            pred_next_actions, _ = self.actforward(pred_next_obss)
            
            pred_next_qs =  torch.cat([critic_old(pred_next_obss, pred_next_actions) for critic_old in self.critics_old], 1)
            ###有两个Q网络，之后取最小值，减少高估
            pred_next_qs = torch.min(pred_next_qs, 1)[0].reshape(num_samples, num_ensembles, batch_size, 1)
            penalty = pred_next_qs.mean(0).std(0)
            if print_penalty:
                print(f"mobile_penalty: {penalty.reshape(1,-1)}")
                print(f"mobile_n_q:{pred_next_qs.mean(0)}")

            return penalty
    def compute_lcb_new(self, obss: torch.Tensor, actions: torch.Tensor, next_obss: torch.Tensor, print_penalty: bool=False):
        if self.critics_V is not None and self.critics_V_model is not None:
            # 计算值函数差异
            v_real = self.get_state_value(next_obss)
            v_model = self.get_state_value_model(next_obss)
            value_penalty = torch.abs(v_model - v_real)/(torch.abs(v_real) + 1e-8)
            if print_penalty:
                print(f"value_penalty: {value_penalty.reshape(1,-1)}")
            # 计算模型不确定性

            pred_next_obss = self.dynamics.predict_next_obs(obss, actions, self._num_samples)
            num_samples, num_ensembles, batch_size, obs_dim = pred_next_obss.shape
            pred_next_obss = pred_next_obss.reshape(-1, obs_dim)
            pred_next_actions, _ = self.actforward(pred_next_obss)
            pred_next_qs = torch.cat([critic_old(pred_next_obss, pred_next_actions) for critic_old in self.critics_old], 1)
            pred_next_qs = torch.min(pred_next_qs, 1)[0].reshape(num_samples, num_ensembles, batch_size, 1)
            model_penalty = pred_next_qs.mean(0).std(0)
            if print_penalty:
                print(f"model_penalty: {model_penalty.reshape(1,-1)}")
            
            # 组合两种penalty
            penalty = 0 * value_penalty + 1 * model_penalty
            if print_penalty:
                print(f"mvp_penalty: {penalty.reshape(1,-1)}")
            
            return penalty

    def learn(self, batch: Dict,print_penalty: bool=False) -> Dict[str, float]:
        real_batch, fake_batch = batch["real"], batch["fake"]
        mix_batch = {k: torch.cat([real_batch[k], fake_batch[k]], 0) for k in real_batch.keys()}
        
        obss, actions, next_obss, rewards, terminals = mix_batch["observations"], mix_batch["actions"], mix_batch["next_observations"], mix_batch["rewards"], mix_batch["terminals"]
        if print_penalty:
            print(f"next_obss:{next_obss}")

        #print(rewards.reshape(1,-1))
        batch_size = obss.shape[0]

        # update critic
        qs = torch.stack([critic(obss, actions) for critic in self.critics], 0)
        with torch.no_grad():
            #######只要改这个地方的penalty计算方式就可以了#######
            ########penalty.shape为（batch_size,1）#######
            penalty = self.compute_lcb(obss, actions, next_obss, print_penalty)
            #penalty[:] = 0
            penalty[:len(real_batch["rewards"])] = 0.0
            
            if print_penalty:
                print(f"mobile_real_penalty: {self._penalty_coef *penalty.reshape(1,-1)}")

            #Q 值最大化备份
            if self._max_q_backup:
                #sample 10 actions
                tmp_next_obss = next_obss.unsqueeze(1) \
                    .repeat(1, 10, 1) \
                    .view(batch_size * 10, next_obss.shape[-1])
                tmp_next_actions, _ = self.actforward(tmp_next_obss)
                #select the max Q(10 results) in a fixed Critic Network \bar{Q_ψ_k}
                tmp_next_qs = torch.cat([critic_old(tmp_next_obss, tmp_next_actions) for critic_old in self.critics_old], 1)
                tmp_next_qs = tmp_next_qs.view(batch_size, 10, len(self.critics_old)).max(1)[0].view(-1, len(self.critics_old))
                #select the min Q in all \bar{Q_ψ_k}_{i}
                next_q = torch.min(tmp_next_qs, 1)[0].reshape(-1, 1)
                #print(next_q)
            else:
            #未采用max_q_backup，相当于只有单次采样，要考虑熵项
                next_actions, next_log_probs = self.actforward(next_obss)
                next_qs = torch.cat([critic_old(next_obss, next_actions) for critic_old in self.critics_old], 1)
                next_q = torch.min(next_qs, 1)[0].reshape(-1, 1)
                # if print_penalty:
                #     print(f"next_q:{next_q.reshape(1,-1)}")

                #生成动作的概率分布需要加上熵
                if not self._deteterministic_backup:
                    next_q -= self._alpha * next_log_probs

                # if print_penalty:    
                #     print(f"next_q_alpha:{next_q.reshape(1,-1)}")
            #TD target: y in paper
            ##########################################
            ##需要在这边去修改penalty的实现方式,离最终状态的步长不一样，所以要有正则项###
            ###########################################
            target_q = (rewards - self._penalty_coef * penalty) + self._gamma * (1 - terminals) * next_q      
            #target_q = rewards + self._gamma * (1 - terminals) * next_q 
            target_q = torch.clamp(target_q, 0, None)

        critic_loss = ((qs - target_q) ** 2).mean()
        #critic_loss = ((qs - target_q) ** 2).mean()+((qs+self._penalty_coef * penalty)**2).mean()
        self.critics_optim.zero_grad()
        critic_loss.backward()
        self.critics_optim.step()

        # update actor
        a, log_probs = self.actforward(obss)
        qas = torch.cat([critic(obss, a) for critic in self.critics], 1)
        if print_penalty:
            print(f"qas:{-torch.min(qas, 1)[0].mean()}")
            print(f"actor_alpha:{self._alpha * log_probs.mean()}")

        actor_loss = -torch.min(qas, 1)[0].mean() + self._alpha * log_probs.mean()
        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        if self._is_auto_alpha:
            log_probs = log_probs.detach() + self._target_entropy
            alpha_loss = -(self._log_alpha * log_probs).mean()
            self.alpha_optim.zero_grad()
            alpha_loss.backward()
            self.alpha_optim.step()
            self._alpha = torch.clamp(self._log_alpha.detach().exp(), 0.0, 1.0)

        self._sync_weight()

        result = {
            "loss/actor": actor_loss.item(),
            "loss/critic": critic_loss.item()
        }

        if self._is_auto_alpha:
            result["loss/alpha"] = alpha_loss.item()
            result["alpha"] = self._alpha.item()

        return result