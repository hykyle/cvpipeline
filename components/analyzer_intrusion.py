# components/intrusion_check.py
from __future__ import annotations
from typing import Any, cast
from registry.registry import reg_op
from pipeline.schedule import FrameContext
from config import PipeStep
from inference.base_infer import DetectPayload, DetectBox
import logger.log as log
from components.keys import BBOX_CROP_REGIONS
import components.utils as utils


@reg_op("analyzer_intrusion")
def op_analyzer_intrusion(
    ctx: FrameContext,
    in_data: DetectPayload | list[DetectPayload | None],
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
    if isinstance(in_data, DetectPayload):
        in_data = [in_data]

    alert_boxes = []
    crop_boxes = cast(list[DetectBox], ctx.cache.get(BBOX_CROP_REGIONS))
    for idx, item in enumerate(in_data):
        if item is None:
            continue

        for box in item.detections:
            log.info(
                crop_boxes[idx].xyxy,
                box.xyxy,
                utils.orig_xyxy(crop_boxes[idx].xyxy, box.xyxy),
            )
            alert_boxes.append(box.xyxy)

    return alert_boxes
