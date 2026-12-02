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
    xyxy: list[float]
    conf: float
    cls_id: int
    cls_name: str


@dataclass(slots=True)
class DetectPayload:
    orig_shape: tuple[int, int]
    detections: list[DetectBox]
    speed: dict[str, float]


@dataclass(slots=True)
class InferTask:
    worker_id: str
    node_id: str
    task_id: str
    image: np.ndarray


@dataclass(slots=True)
class InferResult:
    worker_id: str
    node_id: str
    task_id: str
    ok: bool
    data: Any


class BaseInferPool(ABC):
    @abstractmethod
    def submit_task(self, worker_id: str, node_id: str, img: np.ndarray) -> str | None:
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

    def submit_task(self, worker_id: str, node_id: str, img: np.ndarray) -> str | None:
        task = InferTask(
            worker_id=worker_id,
            node_id=node_id,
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
