import multiprocessing as mp
import numpy as np
from abc import ABC, abstractmethod
import logger.log as log


class BaseSink(ABC):
    """
    推流抽象基类
    统一接口：open / write / close / alive
    """

    def __init__(self, dst_url: str, width: int, height: int, fps: float):
        self.dst_url = dst_url
        self.width = width
        self.height = height
        self.fps = fps
        self._opened: bool = False
        self.stream_bg = np.zeros((height, width, 3), dtype=np.uint8)

    @property
    def is_opened(self) -> bool:
        return self._opened

    def get_size(self) -> tuple[int, int]:
        """返回输出图像尺寸 (width, height)"""
        return self.width, self.height

    @abstractmethod
    def open(self) -> bool:
        """打开推流链路，返回是否成功"""
        pass

    @abstractmethod
    def write(self, frame) -> bool:
        """
        写入一帧图像（np.ndarray BGR）
        返回 False 代表链路异常，上层可做重连
        """
        pass

    @abstractmethod
    def close(self):
        """停止推流、释放资源，保证子进程/管道清理"""
        pass

    @abstractmethod
    def alive(self) -> bool:
        """判断当前推流链路是否存活"""
        pass
