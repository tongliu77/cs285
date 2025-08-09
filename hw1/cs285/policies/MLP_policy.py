"""
Defines a pytorch policy as the agent's actor

Functions to edit:
    2. forward
    3. update
"""

import abc
import itertools
from typing import Any
from torch import nn
from torch.nn import functional as F
from torch import optim

import numpy as np
import torch
from torch import distributions
#定义一个神经网络
from cs285.infrastructure import pytorch_util as ptu
#继承自base_policy
from cs285.policies.base_policy import BasePolicy


def build_mlp(
        input_size: int,
        output_size: int, #也就是最后动作的维度
        n_layers: int,
        size: int
) -> nn.Module:
    """
        Builds a feedforward neural network

        arguments:
            n_layers: number of hidden layers
            size: dimension of each hidden layer
            activation: activation of each hidden layer

            input_size: size of the input layer
            output_size: size of the output layer
            output_activation: activation of the output layer

        returns:
            MLP (nn.Module)
    """
    layers = []
    in_size = input_size
    for _ in range(n_layers):
        layers.append(nn.Linear(in_size, size))
        layers.append(nn.Tanh())
        in_size = size
    layers.append(nn.Linear(in_size, output_size))

    mlp = nn.Sequential(*layers) #将层组合成顺序网络
    return mlp


class MLPPolicySL(BasePolicy, nn.Module, metaclass=abc.ABCMeta):
    """
    Defines an MLP for supervised learning which maps observations to continuous
    actions.

    Attributes
    ----------
    mean_net: nn.Sequential
        A neural network that outputs the mean for continuous actions
    logstd: nn.Parameter
        A separate parameter to learn the standard deviation of actions

    Methods
    -------
    forward:
        Runs a differentiable forwards pass through the network
    update:
        Trains the policy with a supervised learning objective
    """
    def __init__(self,
                 ac_dim,
                 ob_dim,
                 n_layers,
                 size,
                 learning_rate=1e-4,
                 training=True,
                 nn_baseline=False,
                 **kwargs
                 ):
        super().__init__(**kwargs)

        # init vars
        self.ac_dim = ac_dim
        self.ob_dim = ob_dim
        self.n_layers = n_layers
        self.size = size
        self.learning_rate = learning_rate
        self.training = training
        self.nn_baseline = nn_baseline

        self.mean_net = build_mlp(
            input_size=self.ob_dim, #观察空间维度
            output_size=self.ac_dim,
            n_layers=self.n_layers, size=self.size,
        )
        self.mean_net.to(ptu.device)
        self.logstd = nn.Parameter(   
            #可学习参数
            torch.zeros(self.ac_dim, dtype=torch.float32, device=ptu.device)
        )
        self.logstd.to(ptu.device)
        self.optimizer = optim.Adam(
            itertools.chain([self.logstd], self.mean_net.parameters()),
            self.learning_rate
        )
    # 补写一个父类的get_action方法
    def get_action(self, obs: np.ndarray) -> np.ndarray:
        """
        Samples an action from the policy given an observation

        :param obs: np.ndarray of shape (ob_dim,) or (n, ob_dim)
        :return: np.ndarray of shape (ac_dim,) or (n, ac_dim)
        """
        # 确保观测值是二维数组（批量形式）
        if len(obs.shape) == 1:
            obs = obs[None]  # 增加批次维度，变为(1, ob_dim)
    
        # 转换为PyTorch张量并移动到正确设备
        obs_tensor = ptu.from_numpy(obs.astype(np.float32))
        
        # 关闭梯度计算，进行前向传播获取分布
        with torch.no_grad():
            dist = self.forward(obs_tensor)
    
        # 从分布中采样动作
        action_tensor = dist.sample()
    
        # 转换回numpy数组并移除可能的单批次维度
        actions = ptu.to_numpy(action_tensor)
        if actions.shape[0] == 1 and len(obs.shape) == 1:
            actions = actions[0]  # 恢复为(ac_dim,)
    
        return actions
    

    #保存模型 方便后续加载
    def save(self, filepath):
        """
        :param filepath: path to save MLP
        """
        torch.save(self.state_dict(), filepath)

    #策略动作被建模为高斯分布
    def forward(self, observation: torch.FloatTensor) -> Any:
        """
        Defines the forward pass of the network

        :param observation: observation(s) to query the policy
        :return:
            action: sampled action(s) from the policy
        """
        # TODO: implement the forward pass of the network.
        # You can return anything you want, but you should be able to differentiate
        # through it. For example, you can return a torch.FloatTensor. You can also
        # return more flexible objects, such as a
        # `torch.distributions.Distribution` object. It's up to you!
        mean = self.mean_net(observation)  # 计算均值
        std = torch.exp(self.logstd)  # 计算标准差
        dist = distributions.Normal(mean, std)  # 定义高斯分布
        return dist

    def update(self, observations, actions):
        """
        Updates/trains the policy

        :param observations: observation(s) to query the policy
        :param actions: actions we want the policy to imitate
        :return:
            dict: 'Training Loss': supervised learning loss
        """
        # TODO: update the policy and return the loss
        #合适的损失是专家动作在预测分布下的负对数似然
        self.train()
        observations = ptu.from_numpy(observations)  # 转换为torch张量
        actions = ptu.from_numpy(actions)  # 转换为torch张量
        self.optimizer.zero_grad()
        dist = self.forward(observations)  # 获取分布
        loss = -dist.log_prob(actions).mean()  # 计算负对数似然
        loss.backward()  # 反向传播
        self.optimizer.step()  # 优化器更新参数
        return {
            # You can add extra logging information here, but keep this line
            'Training Loss': ptu.to_numpy(loss),
        }
