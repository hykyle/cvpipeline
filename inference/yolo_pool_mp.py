# inference/yolo_pool_mp.py
from __future__ import annotations
import multiprocessing as mp
import queue
import uuid
import time
import numpy as np
import threading
import logger.log as log
from config import ModelConfig
from inference.result_dispatcher import dispatcher
from inference.yolo_replica import YoloDetectPool
from inference.base_infer import BaseInferPool, InferTask, InferResult, InferPoolProxy


def _infer_process_entry(model_cfg: ModelConfig, task_q: mp.Queue, result_q: mp.Queue):
    """
    推理模型子进程入口
    task_q下发包：InferTask
    result_q返回包：InferResult
    """
    pool = YoloDetectPool(model_cfg)

    def collect_loop():
        while True:
            has_data = False
            for rep in pool.replicas:
                while True:
                    try:
                        # 从模型副本的线程队列获取结果
                        task_result = rep.result_q.get_nowait()
                        has_data = True

                        # 将推理结果写入stream work的mq.queue返回队列
                        result_q.put(task_result)
                    except queue.Empty:
                        break

            if not has_data:
                time.sleep(0.0005)

    # 启动回写推理结果线程
    collect_th = threading.Thread(target=collect_loop, daemon=True)
    collect_th.start()

    # 遍历任务队列，提交推理请求
    while True:
        try:
            task = task_q.get(timeout=0.01)
            ok = pool.submit_task(task)
            if not ok:  # 任务队列满时，返回队列满错误提示
                result_q.put(
                    InferResult(
                        worker_id=task.worker_id,
                        node_id=task.node_id,
                        task_id=task.task_id,
                        ok=False,
                        data=queue.Full("replica full"),
                    )
                )
        except queue.Empty:
            continue


class YoloDetectPoolProcess(BaseInferPool):
    def __init__(self, model_cfg: ModelConfig):
        # 任务队列：按所有副本总batch规划
        self.model_cfg = model_cfg
        total_bs = sum(r.batch_size for r in model_cfg.replicas)
        self.task_q: mp.Queue = mp.Queue(maxsize=total_bs * 4)
        self.result_q: mp.Queue = mp.Queue(maxsize=total_bs * 8)

        # 在主进程先把当前模型的result_q注册到全局分发器
        dispatcher.register_model_result_q(self.result_q)

        # 启动推理模型进程，推理进程需要"spawn"模式，重新导入代码构建
        self.proc = log.wrap_spawn_process(
            _infer_process_entry,
            model_cfg,
            self.task_q,
            self.result_q,
        )
        self.proc.start()

    def submit_task(self, worker_id: str, node_id: str, img: np.ndarray) -> str | None:
        """
        提交推理任务
        :param worker_id: stream worker唯一标识（camera_id）
        :param node_id: DAG节点id，区分同一条流里不同模型节点
        :return: task_id / None
        """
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
        # 统一返回通用的推理类代理，解决self无法pickle的问题
        return InferPoolProxy(task_q=self.task_q)

    def is_alive(self) -> bool:
        return self.proc.is_alive()
