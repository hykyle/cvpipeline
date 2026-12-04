from __future__ import annotations
import time
import numpy as np
from typing import Any
from config import CameraConfig, PipeStep
from registry.registry import OP_REGISTRY
import multiprocessing as mp
from inference.base_infer import BaseInferPool


class FrameContext:
    """
    单帧执行上下文，贯穿整条流水线
    """

    __slots__ = (
        "camera_cfg",
        "work_id",
        "frame",
        "ts",
        "cache",
        "reply_q",
        "model_pools",
    )

    def __init__(
        self,
        camera_cfg: CameraConfig,
        frame: np.ndarray,
        reply_q: mp.Queue,
        model_pools: dict[str, BaseInferPool],
    ):
        self.camera_cfg = camera_cfg
        self.work_id = camera_cfg.camera_id
        self.frame = frame
        self.ts = time.time()
        self.cache: dict[str, Any] = {}
        self.reply_q: mp.Queue = reply_q
        self.model_pools: dict[str, BaseInferPool] = model_pools

    def submit_task(self, model: str, img: np.ndarray) -> str | None:
        """提交任务到指定模型的推理线程池队列"""
        pool = self.model_pools[model]
        return pool.submit_task(self.work_id, img)


class PipeScheduler:
    """
    串行流水线调度器
    隐式流：局部变量 prev_out，相邻节点接力传递
    命名缓存流：ctx.cache，配合 input_key / output_key，支持跨节点读取
    """

    def __init__(
        self,
        camera_cfg: CameraConfig,
        reply_q: mp.Queue,
        model_pools: dict[str, BaseInferPool],
    ):
        self.camera_cfg = camera_cfg
        self.pipe_steps: list[PipeStep] = camera_cfg.pipeline
        self.reply_q = reply_q
        self.model_pools = model_pools

    def run(
        self,
        frame: np.ndarray,
    ) -> dict[str, Any]:
        """注意传入的frame若外出是复用buffer,则需要copy后传入"""
        # 构造上下文
        ctx = FrameContext(
            camera_cfg=self.camera_cfg,
            frame=frame,
            reply_q=self.reply_q,
            model_pools=self.model_pools,
        )

        # 遍历pipeline的每个步骤执行
        prev_out: Any = frame
        for step_cfg in self.pipe_steps:
            # 获取显式参数或上节点输出为入参
            if step_cfg.input_key is not None:
                if step_cfg.input_key not in ctx.cache:
                    raise RuntimeError(
                        f"[PipeScheduler] camera={self.camera_cfg.camera_id}, "
                        f"op={step_cfg.op}, require input_key='{step_cfg.input_key}' "
                        f"but not found in cache. "
                        f"Available cache keys: {list(ctx.cache.keys())}"
                    )
                in_data = ctx.cache[step_cfg.input_key]
            else:
                in_data = prev_out

            # 获取流水线节点处理函数
            op_func = OP_REGISTRY.get(step_cfg.op)

            # 执行流水线节点的操作函数
            prev_out = op_func(ctx, in_data, step_cfg)

            # 若显式出参则存到cache缓存
            if step_cfg.output_key is not None:
                ctx.cache[step_cfg.output_key] = prev_out

        return ctx.cache
