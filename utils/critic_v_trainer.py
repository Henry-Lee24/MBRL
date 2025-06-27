import os
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Optional, List, Tuple, Union
from torch.utils.data import DataLoader, TensorDataset, random_split
from utils.logger import Logger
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
        格式化数据用于训练Critic_V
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
            #target_values = torch.clamp(target_values, 0, None)
                
        return target_values
    
    def train_batch(self, obss: torch.Tensor, next_obss: torch.Tensor, rewards: torch.Tensor, terminals: torch.Tensor, flag:bool) -> float:
        """
        训练一个批次的数据
        """
        self.critics_V.train()
        self.critics_V_optim.zero_grad()       
        # 计算目标值
        target_values = self.compute_target_values(next_obss, rewards, terminals)
        if flag:
            print(f"target_train_value:{target_values.reshape(1,-1)[:,:30]}")     
        # 前向传播
        values = torch.stack([critic_v(obss) for critic_v in self.critics_V], 0) 
        if flag:
            print(f"train_value:{values.reshape(2,-1)[:,:30]}") 
        # 计算损失 (MSE)
        loss = ((values - target_values) ** 2).mean()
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
        max_epochs: int = 300,  # 改为可选参数
        batch_size: int = 256,
        holdout_ratio: float = 0.2,
        validation_interval: int = 5,
        #early_stopping_patience: int = 10,
        max_epochs_since_update: int = 5,  # 新增：最大无改进轮数
        min_improvement_threshold: float = 0.005,  # 新增：最小改进阈值
        save_path: Optional[str] = None,
        save_interval: int = 10,  # 每隔多少个epoch保存一次模型
        verbose: bool = True,  # 是否打印详细信息
    ) -> None:
        """
        训练Critic_V网络,支持基于收敛的自动停止
        """
        # 训练循环变量
        pre_val_loss = float('inf')
        best_val_loss = float('inf')
        epoch = 0
        cnt = 0  # 无改进计数器

        # 格式化数据
        obss, next_obss, rewards, terminals = self.format_samples_for_training(data)
        print(f"obss.shape: {obss.shape}")
        
        # 一次性分割数据，固定验证集
        data_size = obss.shape[0]
        holdout_size = min(int(data_size * holdout_ratio), 1000)
        train_size = data_size - holdout_size
        
        # 固定验证集索引
        np.random.seed(42)  # 设置随机种子确保验证集固定
        all_indices = np.arange(data_size)
        np.random.shuffle(all_indices)
        holdout_indices = all_indices[:holdout_size]
        train_indices_pool = all_indices[holdout_size:]  # 训练数据索引池
        
        # 固定验证集数据
        holdout_obss = torch.tensor(obss[holdout_indices], device=self.device, dtype=torch.float32)
        holdout_next_obss = torch.tensor(next_obss[holdout_indices], device=self.device, dtype=torch.float32)
        holdout_rewards = torch.tensor(rewards[holdout_indices], device=self.device, dtype=torch.float32)
        holdout_terminals = torch.tensor(terminals[holdout_indices], device=self.device, dtype=torch.float32)
        #print(f"holdout_rewards: {holdout_rewards}")
        if verbose:
            if self.ifmodel:
                logger.log("训练 Critic_V_model 网络:")
            else:
                logger.log("训练 Critic_V 网络:")
        
        while True:
            epoch += 1
            
            # 每个epoch重新打乱训练集顺序
            np.random.shuffle(train_indices_pool)
            train_indices = train_indices_pool.copy()
            
            # 获取打乱后的训练数据（保持为numpy数组，避免显存爆炸）
            train_obss = obss[train_indices]
            train_next_obss = next_obss[train_indices]
            train_rewards = rewards[train_indices]
            train_terminals = terminals[train_indices]
            
            # 训练阶段 - 遍历整个训练集
            self.critics_V.train()
            total_train_loss = 0.0
            num_batches = (train_size + batch_size - 1) // batch_size  # 向上取整
            
            for batch_idx in range(num_batches):
                flag = False
                if batch_idx % 1000 ==0:
                    flag = True
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, train_size)
                
                # 获取当前batch的数据并转换为tensor
                batch_obss = torch.tensor(train_obss[start_idx:end_idx], device=self.device, dtype=torch.float32)
                batch_next_obss = torch.tensor(train_next_obss[start_idx:end_idx], device=self.device, dtype=torch.float32)
                batch_rewards = torch.tensor(train_rewards[start_idx:end_idx], device=self.device, dtype=torch.float32)
                batch_terminals = torch.tensor(train_terminals[start_idx:end_idx], device=self.device, dtype=torch.float32)
                
                # 训练当前batch
                batch_loss = self.train_batch(batch_obss, batch_next_obss, batch_rewards, batch_terminals,flag)
                total_train_loss += batch_loss                           
            
            # 计算平均训练损失
            avg_train_loss = total_train_loss / num_batches
            
            # 验证阶段（使用固定的验证集）
            self.critics_V.eval()
            val_loss = 0.0           
            with torch.no_grad():               
                # 计算目标值
                target_values = self.compute_target_values(holdout_next_obss, holdout_rewards, holdout_terminals)
                print(f"target_holdout_value:{target_values.reshape(1,-1)[:,:30]}") 
                # 前向传播
                values = torch.stack([critic_v(holdout_obss) for critic_v in self.critics_V], 0)
                #if verbose and epoch % 10 == 0:  # 减少打印频率
                print(f"holdout_value:{values.reshape(2,-1)[:,:30]}")
                # 计算损失
                loss = ((values - target_values) ** 2).mean()
                val_loss = loss.item()
            
            # 日志记录
            if verbose:
                if self.ifmodel:
                    logger.logkv("loss/critic_v_model_train_loss", avg_train_loss)
                    logger.logkv("loss/critic_v_model_val_loss", val_loss)
                    logger.set_timestep(epoch)
                    logger.dumpkvs(exclude=["policy_training_progress"])                
                else:
                    logger.logkv("loss/critic_v_train_loss", avg_train_loss)
                    logger.logkv("loss/critic_v_val_loss", val_loss)
                    logger.set_timestep(epoch)
                    logger.dumpkvs(exclude=["policy_training_progress"])
            
            # # 检查改进
            # if val_loss < best_val_loss:
            #     best_val_loss = val_loss
            #     cnt = 0
            # else:
            #     cnt += 1
            
            # # 收敛停止条件
            # if cnt >= max_epochs_since_update:
            #     if verbose:
            #         logger.log(f"训练收敛：连续 {max_epochs_since_update} 次验证无改进，停止训练")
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