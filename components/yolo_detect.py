import queue
from pipeline.schedule import FrameContext
from registry.registry import reg_op
from config import PipeStep
from typing import Any


@reg_op("object_detect")
def op_object_detect(
    ctx: FrameContext,
    in_data: Any,
    step: PipeStep,
):
    """提交推理任务，等待获取推理结果"""
    worker_id = ctx.camera_cfg.camera_id
    node_id = f"{worker_id}_{step.output_key or step.op}"
    timeout = float(step.params.get("timeout", 1.0))
    pool = ctx.model_pools[str(step.model)]
    task_id = pool.submit_task(worker_id, node_id, in_data)
    if task_id is None:
        return None

    try:
        recv_task_id, recv_node_id, status, payload = ctx.reply_q.get(timeout=timeout)
    except queue.Empty:
        return None

    if recv_task_id != task_id or recv_node_id != node_id:
        return None

    if status == "ok":
        return payload
    return None
