from __future__ import annotations
from registry.registry import reg_op
from pipeline.schedule import FrameContext
from config import PipeStep
from inference.base_infer import DetectPayload
import logger.log as log


@reg_op("ana_det_intrusion")
def op_ana_det_intrusion(
    ctx: FrameContext,
    in_data: DetectPayload | list[DetectPayload | None],
    step: PipeStep,
) -> list[list[int]] | None:
    """
    入侵检测
    配置编排：pipeline上跟在目标检测节点之后
    """
    if in_data is None:
        log.warning("input is None", work_id=ctx.work_id, node_id=step.op)
        return None

    # 统一将in_data转为列表
    if isinstance(in_data, DetectPayload):
        in_data = [in_data]

    alert_boxes = []
    for _, item in enumerate(in_data):
        if item is None:
            continue

        for box in item.detections:
            alert_boxes.append(box.xyxy)

    # 发布推流
    ctx.publish_frame(ctx.frame)

    log.debug(alert_boxes)

    return alert_boxes
