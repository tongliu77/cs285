from cs285.infrastructure.utils import *

# ReplayBuffer 类用于存储强化学习代理与环境的交互经验。
# 这些经验包括观察（状态）、动作、奖励、下一观察和终止标志，存储为数组以便在训练时高效采样。
class ReplayBuffer(object):

    def __init__(self, max_size=1000000):

        self.max_size = max_size # 最大容量 

        # store each rollout
        self.paths = []  # 列表  可通过下标访问每个轨迹

        # store (concatenated) component arrays from each rollout
        self.obs = None  # 存储观察（状态）
        self.acs = None  # 存储动作
        self.rews = None # 存储奖励
        self.next_obs = None # 存储下一观察
        self.terminals = None # 存储终止标志

    def __len__(self):
        if self.obs is not None and len(self.obs) > 0:
            return self.obs.shape[0]
        else:
            return 0

    def add_rollouts(self, paths, concat_rew=True):

        # add new rollouts into our list of rollouts
        for path in paths:
            self.paths.append(path)

        # 转换的函数在utils文件中配置好了
        # convert_listofrollouts 是一个工具函数，将所有轨迹展平为 NumPy 数组

        observations, actions, rewards, next_observations, terminals = (
            convert_listofrollouts(paths, concat_rew))


        if self.obs is None:
            self.obs = observations[-self.max_size:] # 只保留最新的 max_size 个观察 切片操作
            self.acs = actions[-self.max_size:]
            self.rews = rewards[-self.max_size:]
            self.next_obs = next_observations[-self.max_size:]
            self.terminals = terminals[-self.max_size:]
        else:
            # 追加操作
            self.obs = np.concatenate([self.obs, observations])[-self.max_size:]
            self.acs = np.concatenate([self.acs, actions])[-self.max_size:]
            if concat_rew:
                self.rews = np.concatenate(
                    [self.rews, rewards]
                )[-self.max_size:]
            # 奖励可能具有灵活的结构
            else:
                if isinstance(rewards, list): # 如果奖励是列表
                    self.rews += rewards
                else:
                    self.rews.append(rewards) # 如果奖励不是列表，则直接追加
                self.rews = self.rews[-self.max_size:]
            self.next_obs = np.concatenate(
                [self.next_obs, next_observations]
            )[-self.max_size:]
            self.terminals = np.concatenate(
                [self.terminals, terminals]
            )[-self.max_size:]

