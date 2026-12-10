import numpy as np
import logger.log as log
from pipeline.schedule import FrameContext
from registry.registry import reg_op
from config import PipeStep
from inference.base_infer import DetectPayload, DetectBox
from components.keys import CROP_BBOX_REGIONS
from utils.crop import crop_bbox


@reg_op("crop_bbox")
def op_crop_bbox(
    ctx: FrameContext,
    in_data: DetectPayload | list[DetectPayload | None],
    step: PipeStep,
) -> list[np.ndarray] | None:
    """
    目标检测之后的对象裁剪，返回目标的截图
    配置编排：pipeline上跟在目标检测节点之后
    """
    if in_data is None:
        log.warning("input is None", work_id=ctx.work_id, node_id=step.op)
        return None

    # 统一将in_data转为列表
    if isinstance(in_data, DetectPayload):
        in_data = [in_data]

    # 获取相关参数
    expand = float(step.params.get("expand", 1.15))

    # 遍历每个检测结果 payload
    out: list[np.ndarray] = []
    crop_regions: list[DetectBox] = []
    for payload in in_data:
        if payload is None:
            continue
        for item in payload.detections:
            # 裁剪并记录相对于原图的信息
            img, box = crop_bbox(ctx.frame, item.xyxy, expand)
            crop_box = DetectBox(
                xyxy=box,
                conf=item.conf,
                cls_id=item.cls_id,
                cls_name=item.cls_name,
            )
            crop_regions.append(crop_box)
            out.append(img)  # 记录crop之后的图像

    # 记录crop信息到ctx缓存，目标检测的crop插件使用统一的key
    ctx.cache[CROP_BBOX_REGIONS] = crop_regions
    log.debug(f"crop {len(out)} image")
    return out
