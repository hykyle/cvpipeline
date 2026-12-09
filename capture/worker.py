import os
import time
import cv2
from registry.scan import scanner
import multiprocessing as mp
from multiprocessing.context import SpawnProcess
from pipeline.schedule import PipeScheduler
from config import CameraConfig, RuntimeConfig, StreamConfig
from inference.base_infer import BaseInferPool
from inference.result_dispatcher import dispatcher
from stream.base_sink import BaseSink
from stream.ffmpeg_sink import FFmpegSink
import logger.log as log


def init_capture_workers(
    rcfg: RuntimeConfig,
    scfg: StreamConfig,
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
            capture_worker,
            rcfg,
            scfg,
            cam_cfg,
            reply_q,
            model_pools,
        )
        p.start()
        worker_processes.append(p)

    return worker_processes


def capture_worker(
    rcfg: RuntimeConfig,
    scfg: StreamConfig,
    ccfg: CameraConfig,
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

    # 是否需要推流摄像头图像
    sink: BaseSink | None = None
    if scfg.url is not None:
        dst_url = f"{scfg.url.rstrip('/')}/{ccfg.camera_id.lstrip('/')}"
        sink = FFmpegSink(
            dst_url=dst_url,
            width=scfg.width,
            height=scfg.height,
            fps=scfg.fps,
            bitrate=scfg.bitrate,
            encode_type=rcfg.decode_policy,
            gop=scfg.gop,
        )
        if not sink.open():
            log.error("open sink False", scfg)

    # 初始化串行流水线调度器
    scheduler = PipeScheduler(
        camera_cfg=ccfg, reply_q=reply_q, model_pools=model_pools, stream=sink
    )
    log.info(
        "camera started", camera_id=ccfg.camera_id, pid=os.getpid(), rtsp=ccfg.source
    )

    # 解析视频流，无GPU、暂时软解
    last_ts = 0.0
    last_pts = 0.0
    sample_interval: float = 1.0 / ccfg.sample_fps
    cap = cv2.VideoCapture(ccfg.source, cv2.CAP_FFMPEG)
    while True:
        try:
            ret, frame = cap.read()
            if not ret or frame is None:
                # 解码失败/断流，短暂休眠防止死循环CPU跑满
                log.warning("cap.read False", url=ccfg.source, work_id=ccfg.camera_id)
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
            log.exception(f"camera {ccfg.camera_id} frame error: {e}")
            continue
