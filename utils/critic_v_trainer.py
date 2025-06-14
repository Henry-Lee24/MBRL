import os
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Optional, List, Tuple, Union
from torch.utils.data import DataLoader, TensorDataset, random_split
from utils.logger import Logger
from utils.scaler import StandardScaler
from copy import deepcopy
from utils.buffer import ReplayBuffer


class CriticVTrainer:
    """
    增强版Critic_V网络训练器,添加了目标网络、软更新等强化学习技巧
    """
    def __init__(
        self,
        critics_V: nn.ModuleList,
        critics_V_optim: torch.optim.Optimizer,
        tau: float = 0.005,  # 软更新系数
        gamma: float = 0.99,  # 折扣因子
        device: str = "cpu",
        grad_clip: Optional[float] = None,  # 梯度裁剪
        lr_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,  # 学习率调度器
        #update_target_every: int = 1,  # 每隔多少步更新目标网络
        deterministic_backup: bool = False,  # 确定性备份
        max_v_backup: bool = False,  # 最大值备份
        num_samples: int = 10,  # 用于max_v_backup的采样数
        ifmodel: bool = False #判断是否为模型的V网络
    ) -> None:
        self.critics_V = critics_V
        # 创建目标网络并初始化为与主网络相同的权重
        self.critics_V_target = deepcopy(critics_V)
        self.critics_V_target.eval()  # 目标网络始终处于评估模式
        
        self.critics_V_optim = critics_V_optim
        self.lr_scheduler = lr_scheduler
        
        self.tau = tau
        self.gamma = gamma
        self.device = device
        self.grad_clip = grad_clip
        #self.update_target_every = update_target_every
        self.deterministic_backup = deterministic_backup
        self.max_v_backup = max_v_backup
        self.num_samples = num_samples
        self.ifmodel = ifmodel
        
        # 添加数据归一化器
        self.scaler = StandardScaler()
        # 训练步数计数器
        self.update_counter = 0
    
    def _sync_weight(self) -> None:
        """
        使用软更新方式更新目标网络权重
        """
        for target_param, param in zip(self.critics_V_target.parameters(), self.critics_V.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.tau) + param.data * self.tau)
    
    def format_samples_for_training(self, data: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        格式化数据用于训练Critic_V，返回numpy数组用于归一化
        """
        obss = np.array(data["observations"])
        next_obss = np.array(data["next_observations"])
        rewards = np.array(data["rewards"])
        terminals = np.array(data["terminals"])
        
        return obss, next_obss, rewards, terminals
    
    def compute_target_values(self, next_obss: torch.Tensor, rewards: torch.Tensor, terminals: torch.Tensor) -> torch.Tensor:
        """
        计算目标值，使用目标网络
        """
        with torch.no_grad():
            if self.max_v_backup:
                # 类似于max_q_backup的实现
                batch_size = next_obss.shape[0]
                # 重复观测多次以获取多个估计
                tmp_next_obss = next_obss.unsqueeze(1) \
                    .repeat(1, self.num_samples, 1) \
                    .view(batch_size * self.num_samples, next_obss.shape[-1])
                
                # 获取所有目标网络的值估计
                tmp_next_values = torch.cat([critic_v(tmp_next_obss) for critic_v in self.critics_V_target], 1)
                
                # 重塑并取每个样本的最大值，然后在所有critic中取最小值
                tmp_next_values = tmp_next_values.view(batch_size, self.num_samples, len(self.critics_V_target))
                tmp_next_values = tmp_next_values.max(1)[0]  # 取每个样本的最大值
                next_value = torch.min(tmp_next_values, 1)[0].reshape(-1, 1)  # 在所有critic中取最小值
            else:
                # 标准方法：使用目标网络计算下一状态的值
                next_values = torch.cat([critic_v(next_obss) for critic_v in self.critics_V_target], 1)
                next_value = torch.min(next_values, 1)[0].reshape(-1, 1)  # 使用最小值以避免过估计
            
            # 计算目标值: r + γ(1-d)V(s')
            target_values = rewards + self.gamma * (1 - terminals) * next_value
                
        return target_values
    
    def train_batch(self, obss: torch.Tensor, next_obss: torch.Tensor, rewards: torch.Tensor, terminals: torch.Tensor) -> float:
        """
        训练一个批次的数据
        """
        self.critics_V.train()
        self.critics_V_optim.zero_grad()       
        # 计算目标值
        target_values = self.compute_target_values(next_obss, rewards, terminals)     
        # 前向传播
        values = torch.stack([critic_v(obss) for critic_v in self.critics_V], 0)     
        # 计算损失 (MSE)
        loss = ((values - target_values) ** 2).mean(dim=(1,2)).sum()
        # 反向传播
        loss.backward()        
        # 可选：梯度裁剪
        if self.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.critics_V.parameters(), self.grad_clip)
        
        # 优化步骤
        self.critics_V_optim.step()
        
        # 更新目标网络
        self._sync_weight()
        
        # 更新学习率（如果有调度器）
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        return loss.item()
    
    def train_with_batched_data(self, 
                               real_buffer: ReplayBuffer,
                               model_data_generator,
                               args,
                               logger: Logger,
                               max_epochs: int = 200,
                               batch_size: int = 256,
                               data_gen_batch_size: int = 1024,  # 数据生成批量大小
                               save_path: Optional[str] = None,
                               verbose: bool = True) -> None:
        """
        使用批量生成的数据进行训练，避免显存爆炸
        """
        if verbose:
            if self.ifmodel:
                logger.log("开始批量训练 Critic_V_model 网络:")
            else:
                logger.log("开始批量训练 Critic_V 网络:")
        
        # 创建临时buffer用于批量数据
        temp_buffer = ReplayBuffer(
            buffer_size=data_gen_batch_size,
            obs_shape=args.obs_shape,
            obs_dtype=np.float32,
            action_dim=args.action_dim,
            action_dtype=np.float32,
            device=args.device
        )
        
        # 获取真实数据总量
        real_data = real_buffer.sample_all()
        total_samples = len(real_data["observations"])
        
        best_val_loss = float('inf')
        
        for epoch in range(max_epochs):
            epoch_loss = 0.0
            num_batches = 0
            
            # 分批生成和训练
            for i in range(0, total_samples, data_gen_batch_size):
                # 清空临时buffer
                temp_buffer._ptr = 0
                temp_buffer._size = 0
                
                # 获取当前批次的真实数据
                end_idx = min(i + data_gen_batch_size, total_samples)
                batch_real_obs = real_data["observations"][i:end_idx]
                batch_real_actions = real_data["actions"][i:end_idx]
                
                # 生成对应的模型数据
                with torch.no_grad():
                    next_obs, rewards, terminals, _ = model_data_generator.dynamics.step(
                        batch_real_obs, batch_real_actions
                    )
                
                # 添加到临时buffer
                rollout_transitions = {
                    "obss": batch_real_obs,
                    "next_obss": next_obs,
                    "actions": batch_real_actions,
                    "rewards": rewards,
                    "terminals": terminals
                }
                temp_buffer.add_batch(**rollout_transitions)
                
                # 使用这批数据进行训练
                temp_data = temp_buffer.sample_all()
                obss, next_obss, rewards, terminals = self.format_samples_for_training(temp_data)
                
                # 数据归一化
                if not hasattr(self, 'scaler_fitted') or not self.scaler_fitted:
                    self.scaler.fit(obss)
                    self.scaler_fitted = True
                
                obss = self.scaler.transform(obss)
                next_obss = self.scaler.transform(next_obss)
                
                # 转换为tensor
                obss = torch.tensor(obss, device=self.device, dtype=torch.float32)
                next_obss = torch.tensor(next_obss, device=self.device, dtype=torch.float32)
                rewards = torch.tensor(rewards, device=self.device, dtype=torch.float32)
                terminals = torch.tensor(terminals, device=self.device, dtype=torch.float32)
                
                # 分小批次训练
                data_size = obss.shape[0]
                for j in range(0, data_size, batch_size):
                    end_j = min(j + batch_size, data_size)
                    batch_obss = obss[j:end_j]
                    batch_next_obss = next_obss[j:end_j]
                    batch_rewards = rewards[j:end_j]
                    batch_terminals = terminals[j:end_j]
                    
                    batch_loss = self.train_batch(batch_obss, batch_next_obss, batch_rewards, batch_terminals)
                    epoch_loss += batch_loss
                    num_batches += 1
                
                # 清理显存
                if hasattr(torch.cuda, 'empty_cache'):
                    torch.cuda.empty_cache()
            
            # 计算平均损失
            avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
            
            # 日志记录
            if verbose:
                if self.ifmodel:
                    logger.logkv("loss/critic_v_model_train_loss", avg_loss)
                    logger.set_timestep(epoch)
                    logger.dumpkvs(exclude=["policy_training_progress"])
                else:
                    logger.logkv("loss/critic_v_train_loss", avg_loss)
                    logger.set_timestep(epoch)
                    logger.dumpkvs(exclude=["policy_training_progress"])
            
            # 保存最佳模型
            if avg_loss < best_val_loss:
                best_val_loss = avg_loss
                if save_path:
                    self._save_model(save_path, epoch)
        
        # 训练结束
        self.critics_V.eval()
        if verbose:
            logger.log(f"批量训练完成，总共训练了 {max_epochs} 个epoch")
            logger.log(f"最佳训练损失: {best_val_loss:.6f}")
    
    def _save_model(self, save_path: str, epoch: int) -> None:
        """保存模型"""
        import os
        os.makedirs(save_path, exist_ok=True)
        
        if self.ifmodel:
            torch.save({
                'critics_V_model': self.critics_V.state_dict(),
                'critics_V_model_target': self.critics_V_target.state_dict(),
                'optimizer': self.critics_V_optim.state_dict(),
                'epoch': epoch,
            }, os.path.join(save_path, "critic_v_model_best.pth"))
        else:
            torch.save({
                'critics_V': self.critics_V.state_dict(),
                'critics_V_target': self.critics_V_target.state_dict(),
                'optimizer': self.critics_V_optim.state_dict(),
                'epoch': epoch,
            }, os.path.join(save_path, "critic_v_best.pth"))
    
    def train(
        self,
        data: Dict,
        logger: Logger,
        max_epochs: int = 200,  # 改为可选参数
        batch_size: int = 256,
        holdout_ratio: float = 0.2,
        validation_interval: int = 5,
        #early_stopping_patience: int = 10,
        max_epochs_since_update: int = 5,  # 新增：最大无改进轮数
        min_improvement_threshold: float = 0.01,  # 新增：最小改进阈值
        save_path: Optional[str] = None,
        save_interval: int = 10,  # 每隔多少个epoch保存一次模型
        verbose: bool = True,  # 是否打印详细信息
    ) -> None:
        """
        训练Critic_V网络,支持基于收敛的自动停止
        """
        # 格式化数据
        obss, next_obss, rewards, terminals = self.format_samples_for_training(data)
        
        # 数据分割
        data_size = obss.shape[0]
        holdout_size = min(int(data_size * holdout_ratio), 1000)
        train_size = data_size - holdout_size
        train_splits, holdout_splits = torch.utils.data.random_split(range(data_size), (train_size, holdout_size))
        
        # 分割数据
        train_obss, train_next_obss = obss[train_splits.indices], next_obss[train_splits.indices]
        train_rewards, train_terminals = rewards[train_splits.indices], terminals[train_splits.indices]
        holdout_obss, holdout_next_obss = obss[holdout_splits.indices], next_obss[holdout_splits.indices]
        holdout_rewards, holdout_terminals = rewards[holdout_splits.indices], terminals[holdout_splits.indices]
        
        # 数据归一化
        # 对观测进行归一化
        self.scaler.fit(train_obss)
        train_obss = self.scaler.transform(train_obss)
        holdout_obss = self.scaler.transform(holdout_obss)
        train_next_obss = self.scaler.transform(train_next_obss)
        holdout_next_obss = self.scaler.transform(holdout_next_obss)
        
        # 转换为tensor
        train_obss = torch.tensor(train_obss, device=self.device, dtype=torch.float32)
        train_next_obss = torch.tensor(train_next_obss, device=self.device, dtype=torch.float32)
        train_rewards = torch.tensor(train_rewards, device=self.device, dtype=torch.float32)
        train_terminals = torch.tensor(train_terminals, device=self.device, dtype=torch.float32)
        
        holdout_obss = torch.tensor(holdout_obss, device=self.device, dtype=torch.float32)
        holdout_next_obss = torch.tensor(holdout_next_obss, device=self.device, dtype=torch.float32)
        holdout_rewards = torch.tensor(holdout_rewards, device=self.device, dtype=torch.float32)
        holdout_terminals = torch.tensor(holdout_terminals, device=self.device, dtype=torch.float32)
        
        # 训练循环变量
        pre_val_loss = float('inf')
        best_val_loss = float('inf')
        epoch = 0
        cnt = 0  # 无改进计数器
        
        if verbose:
            if self.ifmodel:
                logger.log("训练 Critic_V_model 网络:")
            else:
                logger.log("训练 Critic_V 网络:")
        
        while True:
            epoch += 1
            
            # 训练阶段
            self.critics_V.train()
            train_loss = 0.0
            
            # 生成随机索引
            batch_indices = torch.randperm(train_size)[:batch_size]
            batch_obss = train_obss[batch_indices]
            batch_next_obss = train_next_obss[batch_indices]
            batch_rewards = train_rewards[batch_indices]
            batch_terminals = train_terminals[batch_indices]

            batch_loss = self.train_batch(batch_obss, batch_next_obss, batch_rewards, batch_terminals)
            train_loss += batch_loss * batch_obss.size(0)
             
            train_loss /= train_size
            
            # 验证阶段
            self.critics_V.eval()
            val_loss = 0.0           
            with torch.no_grad():               
                # 计算目标值
                target_values = self.compute_target_values(holdout_next_obss, holdout_rewards, holdout_terminals)
                # 前向传播
                values = torch.stack([critic_v(holdout_obss) for critic_v in self.critics_V], 0)
                # 计算损失
                loss = ((values - target_values) ** 2).mean()
                val_loss += loss.item() * batch_obss.size(0)

            val_loss /= holdout_size
            
            # 日志记录
            if verbose:
                if self.ifmodel:
                    logger.logkv("loss/critic_v_model_train_loss", train_loss)
                    logger.logkv("loss/critic_v_model_val_loss", val_loss)
                    logger.set_timestep(epoch)
                    logger.dumpkvs(exclude=["policy_training_progress"])                
                else:
                    logger.logkv("loss/critic_v_train_loss", train_loss)
                    logger.logkv("loss/critic_v_val_loss", val_loss)
                    logger.set_timestep(epoch)
                    logger.dumpkvs(exclude=["policy_training_progress"])
            
            # # 检查改进
            # if val_loss < pre_val_loss:
            #     # 验证损失有所改善
            #     improvement = (pre_val_loss - val_loss) / pre_val_loss
            #     best_val_loss = val_loss
            #     if improvement >= min_improvement_threshold:
            #         # 显著改进
            #         cnt = 0
            #     else:
            #         # 有改进但不够显著
            #         cnt += 1
            #         if verbose:
            #             logger.log(f"Epoch {epoch}: 验证损失轻微改进 {improvement:.4f} ({cnt}/{max_epochs_since_update})")
            # else:
            #     # 验证损失恶化，不增加计数器，给模型更多机会
            #     if verbose:
            #         logger.log(f"Epoch {epoch}: 验证损失恶化 {val_loss:.6f} > {pre_val_loss:.6f}, 继续训练")
            
            # pre_val_loss = val_loss  
            # # 收敛停止条件
            # if cnt >= max_epochs_since_update:
            #     if verbose:
            #         logger.log(f"训练收敛：连续 {max_epochs_since_update} 次验证无显著改进，停止训练")
            #     break
            
            # 最大epoch限制
            if max_epochs and epoch >= max_epochs:
                if verbose:
                    logger.log(f"达到最大训练轮数 {max_epochs}，停止训练")
                break
        
        # 训练结束后设置为评估模式
        self.critics_V.eval()
        
        if verbose:
            logger.log(f"训练完成，总共训练了 {epoch} 个epoch")
            logger.log(f"最佳验证损失: {best_val_loss:.6f}")
        
        # 确保保存最终模型
        if self.ifmodel:
            ################注意的是，要是存在改模型的pth文件，可能要注意是否覆盖了########################
            if save_path and not os.path.exists(os.path.join(save_path, "critic_v_model_final.pth")):
                os.makedirs(save_path, exist_ok=True)
                torch.save({
                    'critics_V_model': self.critics_V.state_dict(),
                    'critics_V_model_target': self.critics_V_target.state_dict(),
                    'optimizer': self.critics_V_optim.state_dict(),
                    'epoch': epoch,
                }, os.path.join(save_path, "critic_v_model_final.pth"))
        else:
            if save_path and not os.path.exists(os.path.join(save_path, "critic_v_final.pth")):
                os.makedirs(save_path, exist_ok=True)
                torch.save({
                    'critics_V': self.critics_V.state_dict(),
                    'critics_V_target': self.critics_V_target.state_dict(),
                    'optimizer': self.critics_V_optim.state_dict(),
                    'epoch': epoch,
                }, os.path.join(save_path, "critic_v_final.pth"))
    
    def load(self, load_path: str, map_location: Optional[str] = None) -> None:
        """
        加载预训练的模型
        """
        checkpoint = torch.load(load_path, map_location=map_location)
        self.critics_V.load_state_dict(checkpoint['critics_V'])
        
        # 如果存在目标网络权重，也加载它们
        if 'critics_V_target' in checkpoint:
            self.critics_V_target.load_state_dict(checkpoint['critics_V_target'])
        else:
            # 否则从主网络复制
            self.critics_V_target = deepcopy(self.critics_V)
        
        # 如果存在优化器状态，也加载它
        if 'optimizer' in checkpoint and self.critics_V_optim is not None:
            self.critics_V_optim.load_state_dict(checkpoint['optimizer'])
        
        # 设置为评估模式
        self.critics_V.eval()
        self.critics_V_target.eval()