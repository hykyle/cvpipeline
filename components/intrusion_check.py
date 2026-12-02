# components/intrusion_check.py
from __future__ import annotations
from typing import Any
from registry.registry import reg_op
from pipeline.schedule import FrameContext
from config import PipeStep


@reg_op("intrusion_check")
def intrusion_check(
    ctx: FrameContext, in_data, step: PipeStep
) -> dict[str, Any] | None:
    params = step.params
    min_conf: float = params["min_conf"]
    # roi_key 约定为 camera_roi，直接读取相机归一化ROI
    roi = ctx.camera_cfg.roi
    intruder_list = in_data

    alert_boxes = []
    for box in intruder_list:
        if box["conf"] < min_conf:
            continue
        bx1, by1, bx2, by2 = box["xyxy"]
        rx1, ry1, rx2, ry2 = roi
        # 相交判断
        if not (bx2 < rx1 or bx1 > rx2 or by2 < ry1 or by1 > ry2):
            alert_boxes.append(box)

    if alert_boxes:
        return {
            "event": "intrusion_alert",
            "camera_id": ctx.camera_cfg.camera_id,
            "ts": ctx.ts,
            "boxes": alert_boxes,
        }
    return None
