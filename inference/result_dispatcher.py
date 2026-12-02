from __future__ import annotations
import time
import multiprocessing as mp
import threading
import queue
from typing import Dict


class GlobalResultDispatcher:
    def __init__(self):
        # 路由表：worker_id（camera_id）→ worker专属reply_q
        self.route_lock = threading.Lock()
        self.route: Dict[str, mp.Queue] = dict()

        # 所有模型进程的 result_q 注册进来
        self.model_result_qs: list[mp.Queue] = []
        self.running = True

        # 启动Dispatcher线程
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def register_worker(self, worker_id: str, reply_q: mp.Queue):
        """在被主进程启动之前注册StreamWorker对应的mp.Queue"""
        with self.route_lock:
            self.route[worker_id] = reply_q

    def unregister_worker(self, worker_id: str):
        """主进程感知到相机流退出时反注册，防止往关闭队列写"""
        with self.route_lock:
            self.route.pop(worker_id, None)

    def register_model_result_q(self, q: mp.Queue):
        """启动每个模型池（person/helmet）之前把它的result_q注册进来"""
        self.model_result_qs.append(q)

    def _loop(self):
        while self.running:
            # 轮询所有模型的返回队列
            has_data = False
            for rq in self.model_result_qs:
                while True:
                    try:  # 完全遍历每个模型返回队列:(worker_id,task_id,node_id,status,res)
                        worker_id, task_id, node_id, ok, res = rq.get_nowait()
                    except queue.Empty:
                        break
                    has_data = True  # 只要取出一条消息，标记有数据
                    with self.route_lock:  # 路由转发
                        reply_q = self.route.get(worker_id)
                    if reply_q is None:
                        continue

                    try:  # 将模型推理结果写回请求任务的响应队列
                        reply_q.put_nowait((task_id, node_id, ok, res))
                    except queue.Full:
                        pass  # worker队列满，丢弃，上层超时兜底

            # has_data 代表本轮循环有没有消费到任何消息
            if not has_data:
                time.sleep(0.0005)


# 全局单例，main.py全局初始化
dispatcher = GlobalResultDispatcher()
