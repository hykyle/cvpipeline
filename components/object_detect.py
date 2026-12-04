import queue
import logger.log as log
from pipeline.schedule import FrameContext
from registry.registry import reg_op
from config import PipeStep
from typing import Any, cast
import numpy as np
from inference.base_infer import InferResult, DetectPayload


@reg_op("object_detect")
def op_object_detect(
    ctx: FrameContext,
    in_data: np.ndarray | list[np.ndarray],  # 图像或图像列表
    step: PipeStep,
) -> DetectPayload | list[DetectPayload | None] | None:
    """
    提交推理任务，等待获取推理结果
    pipeline上作为第一个节点或跟在图像预处理、图像裁剪节点之后
    """
    if in_data is None:
        log.warning("input is None", work_id=ctx.work_id, node_id=step.op)
        return None

    # 统一将in_data转为列表
    is_single = False
    if isinstance(in_data, np.ndarray):
        in_data = [in_data]
        is_single = True

    # 遍历图像列表提交任务到推理线程池队列
    task_map: dict[str, int] = {}  # task_id -> 输入下标
    for idx, img in enumerate(in_data):
        task_id = ctx.submit_task(str(step.model), img)
        if task_id is None:
            log.warning(
                "submit task fault!", work_id=ctx.work_id, node_id=step.op, idx=idx
            )
            continue
        task_map[task_id] = idx

    # 等待全部结果回来
    timeout = float(step.params.get("timeout", 1.0))
    result_buf: list[DetectPayload | None] = [None] * len(in_data)
    for _ in range(len(task_map)):
        try:  # 超时等待推理返回队列的结果
            infer_result = ctx.reply_q.get(timeout=timeout)
            result = cast(InferResult, infer_result)
        except queue.Empty:
            log.warning("get infer result timeout", ctx.work_id, step.op, timeout)
            return None

        # 检查是否为当前流水线任务
        if result.task_id not in task_map:
            log.warning(
                "unknown task_id returned", work_id=ctx.work_id, task_id=result.task_id
            )
            continue

        idx = task_map.pop(result.task_id)
        if not result.ok:
            log.warning(
                "infer task fault!",
                worker_id=result.worker_id,
                task_id=result.task_id,
            )
        else:
            result_buf[idx] = result.data

    # 单张图像返回单个DetectPayload
    if is_single:
        return result_buf[0]

    # 图像列表返回list[DetectPayload]
    return result_buf
