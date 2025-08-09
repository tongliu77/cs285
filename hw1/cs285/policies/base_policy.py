import abc
import numpy as np

# 在父类中定义一个方法，但不提供具体实现，而是用 raise NotImplementedError 来提醒子类必须重写这个方法才能使用
class BasePolicy(object, metaclass=abc.ABCMeta):
    def get_action(self, obs: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def update(self, obs: np.ndarray, acs: np.ndarray, **kwargs) -> dict:
        """Return a dictionary of logging information."""
        raise NotImplementedError

    def save(self, filepath: str):
        raise NotImplementedError
