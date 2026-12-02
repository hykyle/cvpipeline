import os
import time
from typing import Optional, Any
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
        reply_q = mp.Queue(maxsize=8)

        # 注册到全局分发器路由表
        worker_id = cam_cfg.camera_id
        dispatcher.register_worker(worker_id, reply_q)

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


def read_frame() -> tuple[Optional[Any], float]:
    """
    模拟解码读取帧
    真实实现：rtsp/ffmpeg/gstreamer 解码，返回 (frame_array, pts/采集时间戳)
    返回 frame=None 代表断流、解码失败
    """
    # 替换成你真实的解码器read
    return None, 0.0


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
    # 初始化串行流水线调度器
    try:
        scheduler = PipeScheduler(
            camera_cfg=cfg, reply_q=reply_q, model_pools=model_pools
        )
    except Exception as e:
        log.error(f"camera {cfg.camera_id} init scheduler failed: {e}")
        return

    log.info(
        "camera started", camera_id=cfg.camera_id, pid=os.getpid(), rtsp=cfg.source
    )

    while True:
        try:
            frame, ts = read_frame()
            if frame is None:
                # 解码失败/断流，短暂休眠防止死循环CPU跑满
                time.sleep(0.01)
                continue

            # 【重点】如果解码器是循环buffer复用，必须拷贝！防止串帧
            # frame = frame.copy()

            # 执行流水线：scheduler.run
            cache_result: dict[str, Any] = scheduler.run(frame=frame, ts=ts)

            # 读取告警key（兼容头盔、入侵等告警）
            alert = cache_result.get("helmet_alert") or cache_result.get(
                "intrusion_alert"
            )
            if alert is not None:
                # 打印本地日志，同时可以把告警丢入reply_q回传给主进程
                log.warning(
                    f"camera={alert['camera_id']} event={alert['event']} ts={ts:.3f}"
                )
                reply_q.put(alert)

        except Exception as e:
            # 捕获单帧异常，不导致整个流进程崩溃
            log.error(f"camera {cfg.camera_id} frame error: {e}")
            time.sleep(0.005)
            continue
