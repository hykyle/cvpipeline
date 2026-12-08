import queue
import logger.log as log
from pipeline.schedule import FrameContext
from registry.registry import reg_op
from config import PipeStep
from typing import Any, cast
import numpy as np
from inference.base_infer import InferResult


@reg_op("model_infer")
def op_model_infer(
    ctx: FrameContext,
    in_data: np.ndarray | list[np.ndarray],  # 图像或图像列表
    step: PipeStep,
) -> Any | list[Any | None] | None:
    """
    通用的提交推理任务组件，等待获取推理结果
    配置编排：pipeline上作为第一个节点或跟在图像预处理、图像裁剪节点之后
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
            log.warning("submit fault", work_id=ctx.work_id, node_id=step.op, idx=idx)
            continue
        task_map[task_id] = idx

    # 等待全部结果回来
    timeout = float(step.params.get("timeout", 1.0))
    result_buf: list[Any | None] = [None] * len(in_data)
    while len(task_map) > 0:
        try:  # 超时等待推理返回队列的结果
            infer_result = ctx.reply_q.get(timeout=timeout)
            result = cast(InferResult, infer_result)
        except queue.Empty:
            log.warning("infer timeout", ctx.work_id, step.op, timeout)
            break

        # 非当前流水线的历史超时响应直接丢弃
        if result.task_id not in task_map:
            log.warning("unknown task_id", work_id=ctx.work_id, task_id=result.task_id)
            continue

        cursor = task_map.pop(result.task_id)
        if not result.ok:
            log.warning(
                "infer fault!",
                worker_id=result.worker_id,
                task_id=result.task_id,
            )
        else:
            result_buf[cursor] = result.data

    # 单张图像返回单个DetectPayload
    if is_single:
        return result_buf[0]

    # 图像列表返回list[DetectPayload]
    return result_buf
