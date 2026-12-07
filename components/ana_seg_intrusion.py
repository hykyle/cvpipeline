# components/intrusion_check.py
from __future__ import annotations
from typing import Any, cast
from registry.registry import reg_op
from pipeline.schedule import FrameContext
from config import PipeStep
from inference.base_infer import SegmentPayload, SegmentMask
import logger.log as log


@reg_op("ana_seg_intrusion")
def op_ana_seg_intrusion(
    ctx: FrameContext,
    in_data: SegmentPayload | list[SegmentPayload | None],
    step: PipeStep,
) -> list[list[int]] | None:
    """
    入侵检测
    pipeline上跟在目标检测节点之后
    """
    if in_data is None:
        log.warning("input is None", work_id=ctx.work_id, node_id=step.op)
        return None

    # 统一将in_data转为列表
    if isinstance(in_data, SegmentPayload):
        in_data = [in_data]

    alert_boxes = []
    for idx, item in enumerate(in_data):
        if item is None:
            continue

        for mask in item.masks:
            log.debug(mask.polygon)
            alert_boxes.append(mask.polygon)

    return alert_boxes
