import numpy as np
import logger.log as log
from pipeline.schedule import FrameContext
from registry.registry import reg_op
from config import PipeStep
from inference.base_infer import DetectPayload, DetectBox
from components.keys import BBOX_CROP_REGIONS


@reg_op("crop_bbox")
def op_crop_bbox(
    ctx: FrameContext,
    in_data: DetectPayload | list[DetectPayload | None],
    step: PipeStep,
) -> list[np.ndarray] | None:
    """
    目标检测之后的对象裁剪
    pipeline上跟在目标检测节点之后
    """
    if in_data is None:
        log.warning("input is None", work_id=ctx.work_id, node_id=step.op)
        return None

    # 统一将in_data转为列表
    if isinstance(in_data, DetectPayload):
        in_data = [in_data]

    # 获取相关参数
    frame = ctx.frame
    h, w = frame.shape[:2]
    expand = float(step.params.get("expand", 1.15))

    # 遍历每个检测结果 payload
    out: list[np.ndarray] = []
    crop_regions: list[DetectBox] = []
    for item in in_data:
        if item is None:
            continue
        for item in item.detections:
            x1, y1, x2, y2 = map(float, item.xyxy)
            bw, bh = x2 - x1, y2 - y1
            pad_w = bw * (expand - 1.0) / 2
            pad_h = bh * (expand - 1.0) / 2

            nx1 = max(0, int(round(x1 - pad_w)))
            ny1 = max(0, int(round(y1 - pad_h)))
            nx2 = min(w - 1, int(round(x2 + pad_w)))
            ny2 = min(h - 1, int(round(y2 + pad_h)))
            if nx2 <= nx1 or ny2 <= ny1:
                continue

            # 记录crop关于原图的信息
            crop_box = DetectBox(
                xyxy=[nx1, ny1, nx2, ny2],
                conf=item.conf,
                cls_id=item.cls_id,
                cls_name=item.cls_name,
            )
            crop_regions.append(crop_box)

            # 记录crop之后的图像
            crop_img = frame[ny1:ny2, nx1:nx2]
            out.append(crop_img)
    # 记录crop信息到ctx缓存，目标检测的crop插件统一使用bbox_crop_info为内部信息的key
    ctx.cache[BBOX_CROP_REGIONS] = crop_regions
    log.info(f"crop {len(out)} image")
    return out
