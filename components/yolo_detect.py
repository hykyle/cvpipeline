import queue
import logger.log as log
from pipeline.schedule import FrameContext
from registry.registry import reg_op
from config import PipeStep
from typing import Any, cast
from inference.base_infer import InferResult, DetectPayload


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
        infer_result = ctx.reply_q.get(timeout=timeout)
        if infer_result is not None:
            result = cast(InferResult, infer_result)
        else:
            log.warning("infer result is None", worker_id, node_id)
            return None
    except queue.Empty:
        log.warning("get infer result timeout", worker_id, node_id, timeout)
        return None

    log.info(result)

    if result.task_id != task_id:
        log.warning("task_id is not equal!", result.worker_id, result.task_id, task_id)
        # return None

    if not result.ok:
        log.warning("infer task is Fault!", result.worker_id, result.task_id)
        # return None

    return infer_result.data
