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
from utils.crop import crop_roi, crop_zones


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
    ):
        h, w = orig_frame.shape[:2]
        self.camera_cfg = camera_cfg
        self.work_id = camera_cfg.camera_id
        self.orig_frame = orig_frame  # 视频帧原图
        self.frame = orig_frame  # 用于推理的图像
        self.roi_box = (0, 0, w, h)  # 推理图像在原图的ROI区域
        self.ts = time.time()
        self.cache: dict[str, Any] = {}  # 流水线间传递临时数据的缓存
        self.reply_q: mp.Queue = reply_q  # 推理结果回送队列
        self.model_pools: dict[str, BaseInferPool] = model_pools  # 模型推理池集合
        self.stream = stream  # 推流输出sink，可选

        # 裁剪roi归一化矩形区域
        if self.camera_cfg.roi:
            roi_img, roi_bbox = crop_roi(orig_frame, self.camera_cfg.roi)
            self.frame = roi_img
            self.roi_box = roi_bbox

        # 裁剪zones多边形区域，合并裁剪多个zone
        if self.camera_cfg.zones:
            roi_img, roi_bbox = crop_zones(orig_frame, self.camera_cfg.zones)
            self.frame = roi_img
            self.roi_box = roi_bbox

    def submit_task(self, model: str, img: np.ndarray) -> str | None:
        """提交任务到指定模型的推理线程池队列"""
        pool = self.model_pools[model]
        return pool.submit_task(self.work_id, img)

    def publish_frame(self, img: np.ndarray) -> bool | None:
        """发布图像到推流服务, img尺寸要一致"""
        if self.stream is None:
            return False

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

    def run(self, frame: np.ndarray) -> dict[str, Any]:
        """注意若外部传入的frame是复用buffer,则需要copy后传入"""
        # 构造当前帧上下文
        ctx = FrameContext(
            camera_cfg=self.camera_cfg,
            orig_frame=frame,
            reply_q=self.reply_q,
            model_pools=self.model_pools,
            stream=self.stream,
        )

        # 遍历pipeline的每个步骤执行
        total_dur = 0
        step_records = []
        pre_ts = time.time()
        prev_out: Any = ctx.frame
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

            # 记录执行时间
            end_ts = time.time()
            dur = end_ts - pre_ts
            total_dur += dur
            record = (step_cfg.op, step_cfg.model, round(dur, 6))
            step_records.append(record)
            pre_ts = end_ts

        log.debug(
            "pipeline_summary",
            work_id=self.camera_cfg.camera_id,
            steps=step_records,
            total_dur=round(total_dur, 6),
        )

        return ctx.cache
