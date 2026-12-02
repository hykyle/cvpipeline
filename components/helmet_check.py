# components/helmet_check.py
from __future__ import annotations
from typing import Any
from registry.registry import reg_op
from pipeline.schedule import FrameContext
from config import PipeStep


@reg_op("helmet_check")
def helmet_check(ctx: FrameContext, in_data, step: PipeStep) -> dict[str, Any] | None:
    params = step.params
    min_conf: float = params["min_conf"]
    target_id1: str = params["target_id1"]
    target_id2: str = params["target_id2"]

    person_list = ctx.cache.get(target_id1, [])
    helmet_list = ctx.cache.get(target_id2, [])

    # 简易匹配逻辑：有人无头盔触发告警，你后续可以替换成配对IOU逻辑
    has_person = any(b["conf"] >= min_conf for b in person_list)
    has_helmet = any(b["conf"] >= min_conf for b in helmet_list)

    if has_person and not has_helmet:
        return {
            "event": "helmet_alert",
            "camera_id": ctx.camera_cfg.camera_id,
            "ts": ctx.ts,
            "person_boxes": person_list,
            "helmet_boxes": helmet_list,
        }
    return None
