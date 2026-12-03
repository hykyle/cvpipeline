# components/intrusion_check.py
from __future__ import annotations
from typing import Any, cast
from registry.registry import reg_op
from pipeline.schedule import FrameContext
from config import PipeStep
from inference.base_infer import DetectPayload
import logger.log as log


@reg_op("intrusion_check")
def intrusion_check(
    ctx: FrameContext, in_data: DetectPayload, step: PipeStep
) -> dict[str, Any] | None:

    alert_boxes = []
    payload = cast(DetectPayload, in_data)
    for box in payload.detections:
        alert_boxes.append(box.xyxy)

    if alert_boxes:
        log.info(alert_boxes)
        return {
            "event": "intrusion_alert",
            "camera_id": ctx.camera_cfg.camera_id,
            "ts": ctx.ts,
            "boxes": alert_boxes,
        }
    return None
