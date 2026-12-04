import queue
import logger.log as log
from pipeline.schedule import FrameContext
from registry.registry import reg_op
from config import PipeStep
from typing import Any, cast
import numpy as np
from inference.base_infer import InferResult, DetectPayload


@reg_op("object_segment")
def op_object_segment(
    ctx: FrameContext,
    in_data: np.ndarray | list[np.ndarray],  # 图像或图像列表
    step: PipeStep,
) -> DetectPayload | list[DetectPayload | None] | None:

    return None
