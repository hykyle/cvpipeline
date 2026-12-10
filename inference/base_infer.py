# base_infer.py
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
import queue
import uuid
from dataclasses import dataclass
from typing import Any
import multiprocessing as mp


@dataclass(slots=True)
class DetectBox:
    """目标检测的对象结构体"""

    xyxy: tuple[int, int, int, int]  # 边界框
    conf: float  # 置信度
    cls_id: int  # 标签id
    cls_name: str  # 标签名称


@dataclass(slots=True)
class DetectPayload:
    """目标检测的结果结构体"""

    orig_shape: tuple[int, int]  # 原图尺寸
    detections: list[DetectBox]  # 对象列表
    speed: dict[str, float]  # 检测速度


@dataclass(slots=True)
class SegmentMask:
    """分割单目标 mask 信息"""

    xyxy: tuple[int, int, int, int]
    conf: float
    cls_id: int
    cls_name: str
    mask: np.ndarray  # 二值掩码，H,W bool / uint8
    polygon: list[list[int]]  # 轮廓多边形：[[x1,y1], [x2,y2]]


@dataclass(slots=True)
class SegmentPayload:
    """YOLO 分割结果包，替代 DetectPayload"""

    orig_shape: tuple[int, int]
    masks: list[SegmentMask]
    speed: dict[str, float]


@dataclass(slots=True)
class InferTask:
    """模型服务的推理任务的通用请求"""

    worker_id: str  # 视频流工作进程名称
    task_id: str  # 当前任务uuid
    image: np.ndarray  # 帧图像


@dataclass(slots=True)
class InferResult:
    """模型服务的推理结果的通用响应"""

    worker_id: str  # 视频流工作进程名称
    task_id: str  # 当前任务uuid
    ok: bool  # 推理是否正常
    data: Any  # 推理任务结果，如: DetectPayload


class BaseInferPool(ABC):
    @abstractmethod
    def submit_task(self, worker_id: str, img: np.ndarray) -> str | None:
        pass

    @abstractmethod
    def get_proxy(self) -> "BaseInferPool":
        """返回可序列化代理，统一接口"""
        pass


class InferPoolProxy(BaseInferPool):
    """
    通用推理池代理：可跨spawn pickle，无进程句柄
    所有推理池共用这一个Proxy实现
    """

    def __init__(self, task_q: mp.Queue):
        self.task_q = task_q

    def submit_task(self, worker_id: str, img: np.ndarray) -> str | None:
        task = InferTask(
            worker_id=worker_id,
            task_id=str(uuid.uuid4()),
            image=img,
        )
        try:
            self.task_q.put_nowait(task)
            return task.task_id
        except queue.Full:
            return None

    def get_proxy(self) -> BaseInferPool:
        # 代理本身再get_proxy返回自身，防止二次包装
        return self
