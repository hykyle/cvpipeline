import os
import time
import cv2
import numpy as np
from registry.scan import scanner
import multiprocessing as mp
from multiprocessing.context import SpawnProcess
from pipeline.schedule import PipeScheduler
from config import CameraConfig
from inference.base_infer import BaseInferPool
from inference.result_dispatcher import dispatcher
import logger.log as log


def init_stream_workers(
    cameras: list[CameraConfig],
    model_pools: dict[str, BaseInferPool],
) -> list[SpawnProcess]:
    """创建所有视频流的流水线任务进程"""

    # 2. 逐个启动相机流进程
    worker_processes: list[SpawnProcess] = []
    for cam_cfg in cameras:
        # 创建跨进程返回队列: dispatcher --> stream
        reply_q = mp.Queue(maxsize=300 * 2)

        # 注册到全局分发器路由表
        dispatcher.register_worker(cam_cfg.camera_id, reply_q)

        #  将 reply_q 传给子进程
        p = log.wrap_spawn_process(
            stream_worker,
            cam_cfg,
            reply_q,
            model_pools,
        )
        p.start()
        worker_processes.append(p)

    return worker_processes


def stream_worker(
    cfg: CameraConfig,
    reply_q: mp.Queue,
    model_pools: dict[str, BaseInferPool],
):
    """
    相机流工作进程（独立子进程）
    :param cfg: 单相机配置
    :param reply_q: 结果回传队列（主进程消费告警/结果）
    :param model_pools: 推理池字典，供pipeline内部OP调用
    """

    # 每个进程单独扫描一次components插件
    scanner.scan("components")

    # 初始化串行流水线调度器
    scheduler = PipeScheduler(camera_cfg=cfg, reply_q=reply_q, model_pools=model_pools)
    log.info(
        "camera started", camera_id=cfg.camera_id, pid=os.getpid(), rtsp=cfg.source
    )

    # 解析视频流，无GPU、暂时软解
    last_ts = 0.0
    last_pts = 0.0
    sample_interval: float = 1.0 / cfg.sample_fps
    cap = cv2.VideoCapture(cfg.source, cv2.CAP_FFMPEG)
    while True:
        try:
            ret, frame = cap.read()
            if not ret or frame is None:
                # 解码失败/断流，短暂休眠防止死循环CPU跑满
                log.warning("cap.read False", url=cfg.source, work_id=cfg.camera_id)
                time.sleep(1)
                continue

            # 控制采样率，优先判断帧时间
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if pts > 0:  # 视频流存在帧时间
                dpts = pts - last_pts
                if 0 < dpts and dpts < sample_interval:
                    continue
                else:
                    last_pts = pts
            else:  # 使用系统时间
                ts = time.perf_counter()
                if ts - last_ts < sample_interval:
                    continue
                else:
                    last_ts = ts

            # 执行流水线
            scheduler.run(frame=frame)

        except Exception as e:
            # 捕获单帧异常，不导致整个流进程崩溃
            log.exception(f"camera {cfg.camera_id} frame error: {e}")
            continue
