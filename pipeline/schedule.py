from __future__ import annotations
import time
import cv2
import numpy as np
from typing import Any
from config import CameraConfig, PipeStep
from registry.registry import OP_REGISTRY
import multiprocessing as mp
from inference.base_infer import BaseInferPool
from stream.base_sink import BaseSink
import logger.log as log


class FrameContext:
    """
    单帧执行上下文，贯穿整条流水线
    """

    def __init__(
        self,
        camera_cfg: CameraConfig,
        orig_frame: np.ndarray,
        reply_q: mp.Queue,
        model_pools: dict[str, BaseInferPool],
        stream: BaseSink | None = None,
        stream_bg: np.ndarray | None = None,
    ):
        h, w = orig_frame.shape[:2]
        self.camera_cfg = camera_cfg
        self.work_id = camera_cfg.camera_id
        self.orig_frame = orig_frame  # 视频帧原图
        self.frame = orig_frame  # 用于推理的图像
        self.roi_box = (0, 0, w, h)  # 推理图像在原图的ROI区域
        self.ts = time.time()
        self.cache: dict[str, Any] = {}
        self.reply_q: mp.Queue = reply_q
        self.model_pools: dict[str, BaseInferPool] = model_pools
        self.stream = stream
        self.stream_bg = stream_bg

        # 归一化坐标转像素坐标，钳位防止越界
        if self.camera_cfg.roi:
            roi = self.camera_cfg.roi
            x1 = int(np.clip(roi[0] * w, 0, w))
            y1 = int(np.clip(roi[1] * h, 0, h))
            x2 = int(np.clip(roi[2] * w, 0, w))
            y2 = int(np.clip(roi[3] * h, 0, h))
            if x2 > x1 and y2 > y1:
                # roi满足x2>x1、y2>y1才作为有效的推理图像
                self.frame = orig_frame[y1:y2, x1:x2]
                self.roi_box = (x1, y1, x2, y2)

    def submit_task(self, model: str, img: np.ndarray) -> str | None:
        """提交任务到指定模型的推理线程池队列"""
        pool = self.model_pools[model]
        return pool.submit_task(self.work_id, img)

    def publish_frame(self, img: np.ndarray) -> bool | None:
        """发布图像到推流服务； 匹配推流尺寸letterbox缩放; img尺寸要一致"""
        if self.stream is None or self.stream_bg is None:
            return False

        out_w, out_h = self.stream.get_size()
        h, w = img.shape[:2]

        # 原图尺寸完全一致，直接发送
        if w == out_w and h == out_h:
            return self.stream.write(img)

        # 宽高比一致：等比例缩放后刚好填满目标，不需要补边
        if w * out_h == h * out_w:
            img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            return self.stream.write(img)

        # 需要 letterbox 补边
        scale = min(out_w / w, out_h / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        out_w, out_h = self.stream.get_size()
        pad_left = (out_w - new_w) // 2
        pad_top = (out_h - new_h) // 2

        # 复用预分配背景，发布的图像尺寸要一致，摄像头帧图像
        self.stream_bg[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = img
        img = self.stream_bg

        return self.stream.write(img)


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
        stream: BaseSink | None = None,
    ):
        self.camera_cfg = camera_cfg
        self.pipe_steps: list[PipeStep] = camera_cfg.pipeline
        self.reply_q = reply_q
        self.model_pools = model_pools
        self.stream = stream
        if stream is not None:
            self.out_w, self.out_h = stream.get_size()
            self.stream_bg = np.zeros((self.out_h, self.out_w, 3), dtype=np.uint8)

    def run(self, frame: np.ndarray) -> dict[str, Any]:
        """注意若外部传入的frame是复用buffer,则需要copy后传入"""
        # 构造当前帧上下文
        ctx = FrameContext(
            camera_cfg=self.camera_cfg,
            orig_frame=frame,
            reply_q=self.reply_q,
            model_pools=self.model_pools,
            stream=self.stream,
            stream_bg=self.stream_bg,
        )

        # 遍历pipeline的每个步骤执行
        total_dur = 0
        step_records = []
        prev_out: Any = ctx.frame
        for step_cfg in self.pipe_steps:
            ts = time.time()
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

            # 记录执行时间
            dur = time.time() - ts
            total_dur += dur
            record = (step_cfg.op, step_cfg.model, round(dur, 6))
            step_records.append(record)

        log.debug(
            "pipeline_summary",
            work_id=self.camera_cfg.camera_id,
            steps=step_records,
            total_dur=total_dur,
        )

        return ctx.cache
