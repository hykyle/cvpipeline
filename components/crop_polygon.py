import numpy as np
import logger.log as log
from pipeline.schedule import FrameContext
from registry.registry import reg_op
from config import PipeStep
from inference.base_infer import DetectPayload, DetectBox
from components.keys import CROP_SEG_REGIONS


@reg_op("crop_polygon")
def op_crop_polygon(
    ctx: FrameContext,
    in_data: DetectPayload | list[DetectPayload | None],
    step: PipeStep,
) -> list[np.ndarray] | None:
    """
    图像分割之后的对象裁剪,
    配置编排：pipeline上跟在目标检测节点之后
    """
    # TODO
    return None
