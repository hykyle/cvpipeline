# inference/yolo_replica.py
import threading
import queue
import time
import torch
import os
import numpy as np
from ultralytics import YOLO
import logger.log as log
from config import ModelConfig, ModelReplica
from inference.base_infer import InferTask, InferResult, DetectBox, DetectPayload


class YoloDetectReplica:
    """
    YOLO 推理副本实例
    运行在【模型子进程内部】，副本内部为独立线程，实现攒批推理
    职责：接收推理任务、攒批、批量YOLO推理、将结果送入副本结果队列
    通信：进程内使用 queue.Queue（线程安全轻量队列）
    """

    def __init__(self, model_cfg: ModelConfig, replica_cfg: ModelReplica):
        self.model_cfg = model_cfg  # 模型基础配置
        self.replica_cfg = replica_cfg  # 当前副本配置
        self.device = replica_cfg.device  # 推理设备，cuda:0 / cpu
        self.batch_size = replica_cfg.batch_size  # 单批最大任务数
        self.batch_wait = replica_cfg.batch_wait_ms / 1000.0  # 攒批超时时间(秒)
        self.running = True  # 运行开关，用于优雅退出

        # 加载YOLO模型，兼容cuda不可用降级到cpu
        device = self.device if torch.cuda.is_available() else "cpu"
        self.model = YOLO(model_cfg.weights).to(device)
        self.task_q = queue.Queue(maxsize=64)  # 模型副本线程的任务输入队列
        self.result_q = queue.Queue(maxsize=256)  # 模型副本线程的结果输出队列

        # 模型预热
        self._warmup()

        # 启动攒批推理后台线程
        self.thread = threading.Thread(target=self._batch_loop, daemon=True)
        self.thread.start()

    def submit(self, task: InferTask) -> bool:
        """
        提交推理任务到副本队列，非阻塞
        :param task: (worker_id, node_id, task_id, img)
        :return: True 入队成功；False 队列满，任务丢弃
        """
        try:
            self.task_q.put_nowait(task)
            return True
        except queue.Full:
            return False

    def _warmup(self):
        imgsz = self.model_cfg.imgsz
        warmup_batch = min(2, self.batch_size)
        # 构造和业务完全一致：uint8 BGR 图片数组
        dummy_imgs = [
            np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
            for _ in range(warmup_batch)
        ]
        try:
            self.model.predict(
                source=dummy_imgs,
                conf=self.model_cfg.conf,
                iou=self.model_cfg.iou,
                imgsz=imgsz,
                verbose=False,
            )
            log.info(
                "warmup success",
                model_type=self.model_cfg.model_type,
                pid=os.getpid(),
                device=self.device,
                imgsz={imgsz},
            )
        except Exception as e:
            log.error(f"warmup warning, skip warmup: {e}")

    def _batch_loop(self) -> None:
        """
        攒批推理主循环
        攒批策略：凑满 batch_size 或者等待 batch_wait 超时，满足其一即推理
        """
        while self.running:
            batch: list[InferTask] = []
            batch_start_ts = time.time()

            # 攒批收集任务
            while len(batch) < self.batch_size:
                remain_time = self.batch_wait - (time.time() - batch_start_ts)
                if remain_time <= 0:
                    break

                try:
                    item = self.task_q.get(timeout=remain_time)
                    batch.append(item)
                except queue.Empty:
                    break

            # 本轮没有收集到任务，跳过
            if not batch:
                continue

            try:  # 提取批量中的图片数据进行模型推理
                imgs = [it.image for it in batch]
                res_list = self.model(
                    imgs,
                    imgsz=self.model_cfg.imgsz,
                    conf=self.model_cfg.conf,
                    iou=self.model_cfg.iou,
                    verbose=False,
                )
            except Exception as e:
                # 推理异常，全部回填异常结果
                for task in batch:
                    self.result_q.put(
                        InferResult(
                            worker_id=task.worker_id,
                            node_id=task.node_id,
                            task_id=task.task_id,
                            ok=False,
                            data=e,
                        )
                    )
                continue

            # 按批次顺序打包结果送入结果队列
            for task, res in zip(batch, res_list):
                det_list = []
                if len(res.boxes) > 0:
                    # 全部挪到CPU，转numpy
                    xyxy_arr = res.boxes.xyxy.cpu().numpy()
                    conf_arr = res.boxes.conf.cpu().numpy()
                    cls_arr = res.boxes.cls.cpu().numpy().astype(int)
                    for xyxy, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                        det_list.append(
                            DetectBox(
                                xyxy=xyxy.tolist(),
                                conf=float(conf),
                                cls_id=int(cls_id),
                                cls_name=res.names[cls_id],
                            )
                        )
                payload = DetectPayload(
                    orig_shape=res.orig_shape,
                    detections=det_list,
                    speed=res.speed,
                )
                self.result_q.put(
                    InferResult(
                        worker_id=task.worker_id,
                        node_id=task.node_id,
                        task_id=task.task_id,
                        ok=True,
                        data=payload,
                    )
                )


class YoloDetectPool:
    """
    模型子进程内部线程池，管理一组 YoloDetectReplica
    使用轮询策略分发任务到各个副本，对外接口给子进程入口调用
    """

    def __init__(self, model_cfg: ModelConfig):
        self.cursor = 0  # 轮询游标
        self.lock = threading.Lock()  # 保护游标并发安全

        # 构建模型副本(线程)列表
        self.replicas = [YoloDetectReplica(model_cfg, rc) for rc in model_cfg.replicas]

    def submit_task(self, task: InferTask) -> bool:
        """
        轮询选择一个副本提交任务
        :return: True 成功提交到副本队列；False 副本队列满
        """
        with self.lock:
            selected_rep = self.replicas[self.cursor]
            self.cursor = (self.cursor + 1) % len(self.replicas)
        return selected_rep.submit(task)
