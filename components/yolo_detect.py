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
) -> DetectPayload | None:
    """提交推理任务，等待获取推理结果"""
    # 提交任务到推理线程池队列
    task_id = ctx.submit_task(str(step.model), in_data)
    if task_id is None:
        log.warning("submit task fault!", work_id=ctx.work_id, node_id=step.op)
        return None

    try:  # 超时等待推理返回队列的结果
        timeout = float(step.params.get("timeout", 1.0))
        infer_result = ctx.reply_q.get(timeout=timeout)
        if infer_result is not None:
            result = cast(InferResult, infer_result)
        else:
            log.warning("infer result is None", ctx.work_id, step.op)
            return None
    except queue.Empty:
        log.warning("get infer result timeout", ctx.work_id, step.op, timeout)
        return None

    if result.task_id != task_id:
        log.warning("task_id is not equal!", result.worker_id, result.task_id, task_id)
    if not result.ok:
        log.warning("infer task is Fault!", result.worker_id, result.task_id)
    return result.data
