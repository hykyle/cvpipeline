from __future__ import annotations
import queue
import time
import torch
import os
import uuid
import threading
import numpy as np
import multiprocessing as mp
from ultralytics import YOLO
import logger.log as log
from config import ModelConfig, ModelReplica
from inference.result_dispatcher import dispatcher
import inference.base_infer as binfer
from registry.registry import reg_infer


class YoloSegmentReplica:
    """YOLO 图像分割副本，进程内线程攒批推理"""

    def __init__(self, model_cfg: ModelConfig, replica_cfg: ModelReplica):
        self.running = True  # 运行开关，用于优雅退出
        self.model_cfg = model_cfg  # 模型基础配置
        self.replica_cfg = replica_cfg  # 当前副本配置
        self.batch_size = replica_cfg.batch_size  # 单批最大任务数
        self.batch_wait = replica_cfg.batch_wait_ms / 1000.0  # 攒批超时时间(秒)
        self.device = replica_cfg.device if torch.cuda.is_available() else "cpu"

        # 加载YOLO模型，兼容cuda不可用降级到cpu
        self.model = YOLO(model_cfg.weights).to(self.device)
        # 模型副本线程的任务输入队列
        self.task_q = queue.Queue(maxsize=self.batch_size * 4)
        # 模型副本线程的结果输出队列，一次检测最多返回的目标数量检查
        self.result_q = queue.Queue(maxsize=self.batch_size * 300)

        self._warmup()  # 模型预热

        # 启动攒批推理后台线程
        self.thread = threading.Thread(target=self._batch_loop, daemon=True)
        self.thread.start()

    def submit(self, task: binfer.InferTask) -> bool:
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
                "segment warmup success",
                model_type=self.model_cfg.model_type,
                pid=os.getpid(),
                device=self.device,
                imgsz=imgsz,
            )
        except Exception as e:
            log.error(f"seg warmup warning, skip: {e}")

    def _batch_loop(self) -> None:
        """
        攒批推理主循环
        攒批策略：凑满 batch_size 或者等待 batch_wait 超时，满足其一即推理
        """
        while self.running:
            batch: list[binfer.InferTask] = []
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
                        binfer.InferResult(
                            worker_id=task.worker_id,
                            task_id=task.task_id,
                            ok=False,
                            data=e,
                        )
                    )
                continue

            # 按批次顺序打包结果送入响应队列
            for task, res in zip(batch, res_list):
                mask_list: list[binfer.SegmentMask] = []
                if res.masks is not None and len(res.masks.data) > 0:
                    polys = res.masks.xy
                    mask_tensor = res.masks.data.cpu().numpy()
                    xyxy_arr = res.boxes.xyxy.cpu().numpy().round().astype(np.int32)
                    conf_arr = res.boxes.conf.cpu().numpy()
                    cls_arr = res.boxes.cls.cpu().numpy().astype(int)

                    for mask, poly, xyxy, conf, cls_id in zip(
                        mask_tensor, polys, xyxy_arr, conf_arr, cls_arr
                    ):
                        mask = (mask > 0.5).astype(np.uint8) * 255
                        polygon = poly.round().astype(np.int32).tolist()
                        mask_list.append(
                            binfer.SegmentMask(
                                xyxy=xyxy.tolist(),
                                conf=int(conf * 100) / 100,  # 截短小数位长度
                                cls_id=int(cls_id),
                                cls_name=res.names[int(cls_id)],
                                mask=mask,
                                polygon=polygon,
                            )
                        )

                payload = binfer.SegmentPayload(
                    orig_shape=res.orig_shape,
                    masks=mask_list,
                    speed=res.speed,
                )
                self.result_q.put(
                    binfer.InferResult(
                        worker_id=task.worker_id,
                        task_id=task.task_id,
                        ok=True,
                        data=payload,
                    )
                )


class YoloSegmentPool:
    """进程内管理多个图像分割副本线程，轮询分发"""

    def __init__(self, model_cfg: ModelConfig):
        # 轮询游标
        self.cursor = 0
        self.lock = threading.Lock()

        # 构建模型副本(线程)列表
        self.replicas = [YoloSegmentReplica(model_cfg, rc) for rc in model_cfg.replicas]

    def submit_task(self, task: binfer.InferTask) -> bool:
        with self.lock:
            rep = self.replicas[self.cursor]
            self.cursor = (self.cursor + 1) % len(self.replicas)
        return rep.submit(task)


def _segment_proc_entry(model_cfg: ModelConfig, task_q: mp.Queue, result_q: mp.Queue):
    """
    推理模型子进程入口
    task_q下发包：InferTask
    result_q返回包：InferResult
    """
    pool = YoloSegmentPool(model_cfg)

    def collect_loop():
        while True:
            has_data = False
            for rep in pool.replicas:
                while True:
                    try:
                        # 获取模型推理结果，写回进程输出队列
                        ret = rep.result_q.get_nowait()
                        result_q.put(ret)
                        has_data = True
                    except queue.Empty:
                        break
            if not has_data:
                time.sleep(0.001)

    # 启动回写推理结果线程
    collect_th = threading.Thread(target=collect_loop, daemon=True)
    collect_th.start()

    # 遍历任务队列，提交推理请求
    while True:
        try:
            task = task_q.get(timeout=0.01)
            ok = pool.submit_task(task)
            if not ok:
                result_q.put(
                    binfer.InferResult(
                        worker_id=task.worker_id,
                        task_id=task.task_id,
                        ok=False,
                        data=queue.Full("seg replica full"),
                    )
                )
        except queue.Empty:
            continue


@reg_infer("yolo_segment")
class YoloSegmentProcess(binfer.BaseInferPool):
    """对外主进程句柄"""

    def __init__(self, model_cfg: ModelConfig):
        self.model_cfg = model_cfg
        total_bs = sum(r.batch_size for r in model_cfg.replicas)
        self.task_q: mp.Queue = mp.Queue(maxsize=total_bs * 4)
        self.result_q: mp.Queue = mp.Queue(maxsize=total_bs * 300)

        dispatcher.register_model_result_q(self.result_q)

        self.proc = log.wrap_spawn_process(
            _segment_proc_entry,
            model_cfg,
            self.task_q,
            self.result_q,
        )
        self.proc.start()

    def submit_task(self, worker_id: str, img: np.ndarray) -> str | None:
        task = binfer.InferTask(
            worker_id=worker_id,
            task_id=str(uuid.uuid4()),
            image=img,
        )
        try:
            self.task_q.put_nowait(task)
            return task.task_id
        except queue.Full:
            return None

    def get_proxy(self) -> binfer.BaseInferPool:
        return binfer.InferPoolProxy(task_q=self.task_q)

    def is_alive(self) -> bool:
        return self.proc.is_alive()
