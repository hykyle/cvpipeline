import cv2
import numpy as np
import requests
from concurrent.futures import ThreadPoolExecutor
import logger.log as log

COLOR_MAP = {
    "red": (0, 0, 255),  # 红色
    "blue": (255, 0, 0),  # 蓝色
    "green": (0, 255, 0),  # 绿色
    "yellow": (0, 255, 255),  # 黄色
    "purple": (255, 0, 255),  # 紫色
    "white": (255, 255, 255),  # 白色
    "orange": (0, 165, 255),  # 橙色
    "pink": (203, 192, 255),  # 粉色
    "cyan": (255, 255, 0),  # 青色
    "gray": (128, 128, 128),  # 灰色
    "brown": (42, 42, 165),  # 棕色
    "lime": (0, 255, 128),  # 青柠色
    "teal": (128, 128, 0),  # 水鸭色
    "maroon": (0, 0, 128),  # 褐红色
    "navy": (128, 0, 0),  # 藏青色
    "olive": (0, 128, 128),  # 橄榄绿
    "magenta": (255, 0, 255),  # 品红
    "gold": (0, 215, 255),  # 金色
    "silver": (192, 192, 192),  # 银色
}


# ================================
# 后处理
# ================================
def clean_mask(
    mask: np.ndarray,
    bbox: tuple[int, int, int, int] | list[int] | None = None,
) -> np.ndarray:
    """
    将mask在bbox以外区域清零，消除bbox外噪点（YOLO分割专用）
    :param mask: 单通道二值/概率mask，H,W
    :param bbox: 同图坐标系 xyxy
    :return: 裁剪屏蔽后的mask
    """
    if bbox is None:
        return mask

    x1, y1, x2, y2 = bbox
    h, w = mask.shape[:2]

    # 边界保护，防止越界
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)

    cleaned = np.zeros_like(mask)
    cleaned[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
    return cleaned


def mask_colorize(
    mask: np.ndarray,
    color: str | tuple[int, int, int] = "red",
    bbox: tuple[int, int, int, int] | list[int] | None = None,
) -> np.ndarray:
    """
    原图尺度单通道mask着色，输出BGR彩色掩码图
    :param mask: 原图尺度单通道二值 mask (H,W)
    :param color: 颜色名("red"/"blue"/"green") 或者 BGR 元组
    :param bbox: 原图坐标系 xyxy，None 则不做框内屏蔽
    :return: 同尺寸 BGR 彩色掩码
    """

    mask = clean_mask(mask, bbox)
    if isinstance(color, str):
        color = COLOR_MAP[color.lower()]

    h, w = mask.shape[:2]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[mask > 0] = color
    return canvas


def orig_mask(
    crop_xyxy: tuple[int, int, int, int] | list[int],
    sub_mask: np.ndarray,
    origin_h: int,
    origin_w: int,
    color: str | tuple[int, int, int] = "red",
    bbox: tuple[int, int, int, int] | list[int] | None = None,
) -> np.ndarray:
    """
    将裁剪图上的分割 mask 恢复到原图坐标系，mask 区域填充指定颜色
    :param crop_xyxy: 裁剪区域在原图上 xyxy
    :param sub_mask: 裁剪图内二值 mask (H,W)
    :param origin_h: 原图高
    :param origin_w: 原图宽
    :param color: 颜色名("red"/"blue"/"green") 或者 BGR 元组
    :param bbox: 子图坐标系 xyxy，None 则不做框内屏蔽
    :return: 原图尺度 BGR 彩色掩码
    """
    rx1, ry1, rx2, ry2 = crop_xyxy
    if isinstance(color, str):
        color = COLOR_MAP[color.lower()]

    sub_mask = clean_mask(sub_mask, bbox)
    full_color = np.zeros((origin_h, origin_w, 3), dtype=np.uint8)
    roi = full_color[ry1:ry2, rx1:rx2]
    roi[sub_mask > 0] = color

    return full_color


def orig_polygon(
    crop_xyxy: tuple[int, int, int, int] | list[int],
    polygon: np.ndarray | list[list[int]],
) -> np.ndarray | list[list[int]]:
    """
    图像分割多边形轮廓点恢复到原图坐标系
    :param crop_xyxy: 裁剪区域在原图上 xyxy
    :param polygon: 轮廓，支持 np.ndarray（opencv 格式）或 list[list[int]]
    :return: 平移后的轮廓，类型和输入保持一致
    """
    rx1, ry1, _, _ = crop_xyxy

    if isinstance(polygon, np.ndarray):
        offset = np.array([rx1, ry1], dtype=polygon.dtype)
        return polygon + offset
    else:
        # 二维list:[[x,y],[x,y]]
        return [[x + rx1, y + ry1] for x, y in polygon]


def orig_xyxy(
    crop_xyxy: tuple[int, int, int, int] | list[int],
    sub_xyxy: tuple[int, int, int, int] | list[int],
) -> tuple[int, int, int, int] | list[int]:
    """恢复crop子图的bbox到原图的坐标系"""
    rx1, ry1, _, _ = crop_xyxy
    cx1, cy1, cx2, cy2 = sub_xyxy

    ox1 = rx1 + cx1
    oy1 = ry1 + cy1
    ox2 = rx1 + cx2
    oy2 = ry1 + cy2

    result = (ox1, oy1, ox2, oy2)
    if isinstance(crop_xyxy, list):
        return list(result)
    return result


# ================================
# 图像绘制
# ================================
def draw_bbox(
    image: np.ndarray,
    xyxy: tuple[int, int, int, int] | list[int],
    color: str | tuple[int, int, int] = "red",
    thickness: int = 2,
    copy: bool = True,
) -> np.ndarray:
    """
    在原图上绘制矩形 bbox
    :param image: BGR 原图
    :param xyxy: bbox的xyxy
    :param color: 颜色名或 BGR 元组
    :param thickness: 框线粗细
    :param copy: True 复制再绘制；False 原地修改原图
    :return: 绘制后的图像
    """
    if isinstance(color, str):
        color = COLOR_MAP[color.lower()]

    if copy:
        img_out = image.copy()
    else:
        img_out = image

    x1, y1, x2, y2 = xyxy
    cv2.rectangle(img_out, (x1, y1), (x2, y2), color, thickness)
    return img_out


def draw_polygon(
    image: np.ndarray,
    polygon: np.ndarray | list[list[int]],
    color: str | tuple[int, int, int] = "red",
    fill: bool = True,
    thickness: int = 2,
    copy: bool = True,
) -> np.ndarray:
    """
    在原图上绘制多边形（填充或描边）
    :param image: BGR 原图
    :param polygon: 多边形点集，支持 np.ndarray(opencv 轮廓) / list[list[int]]
    :param color: 颜色名或 BGR 元组
    :param fill: True=填充，False=只画边线
    :param thickness: 边线粗细，fill=True 时该参数无效
    :param copy: True 拷贝副本；False 在原图上绘制
    :return: 绘制后的新图（不修改原图）
    """
    if isinstance(color, str):
        color = COLOR_MAP[color.lower()]

    if copy:
        img_out = image.copy()
    else:
        img_out = image

    # 统一转为 opencv 需要的 (N,1,2) int32 格式
    if isinstance(polygon, list):
        pts = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
    else:
        pts = polygon.astype(np.int32)

    if fill:
        cv2.fillPoly(img_out, [pts], color)
    else:
        cv2.polylines(img_out, [pts], isClosed=True, color=color, thickness=thickness)
    return img_out


def draw_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: str | tuple[int, int, int] = "red",
    bbox: tuple[int, int, int, int] | list[int] | None = None,
    alpha: float = 0.5,
    copy: bool = True,
) -> np.ndarray:
    """
    在原图上叠加半透明掩码
    :param image: BGR 原图
    :param mask: 和原图同尺寸单通道 mask (H,W)
    :param color: 颜色名或 BGR 元组
    :param bbox: 同图坐标系 xyxy，传入则先清除框外噪点
    :param alpha: 掩码透明度，0~1
    :param copy: True 复制再绘制；False 原地修改原图
    :return: 叠加后的图像
    """
    mask = clean_mask(mask, bbox)

    if isinstance(color, str):
        color = COLOR_MAP[color.lower()]

    if copy:
        img_out = image.copy()
    else:
        img_out = image

    overlay = img_out.copy()
    overlay[mask > 0] = color
    cv2.addWeighted(overlay, alpha, img_out, 1 - alpha, 0, dst=img_out)
    return img_out
