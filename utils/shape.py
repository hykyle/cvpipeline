import numpy as np
import cv2
from typing import Any
from shapely.geometry import Polygon

# 计算轮廓面积 cv2.contourArea(contour)
# 计算轮廓周长 cv2.arcLength(contour, closed)


def min_area_rect(
    contour: np.ndarray,
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """
    最小旋转外接矩形
    :param contour: OpenCV 原生轮廓
    :return: (中心点(x,y), (宽,高), 旋转角度)
    """
    center_seq, size_seq, angle = cv2.minAreaRect(contour)
    cx, cy = map(float, center_seq)
    w, h = map(float, size_seq)
    return (cx, cy), (w, h), float(angle)


def contour_centroid(contour: np.ndarray) -> tuple[float, float] | None:
    """
    轮廓质心
    :param contour: OpenCV 原生轮廓
    :return: (cx, cy)；面积过小时返回 None
    """
    moments = cv2.moments(contour)
    area = moments["m00"]
    if area < 1e-6:
        return None
    cx = moments["m10"] / area
    cy = moments["m01"] / area
    return float(cx), float(cy)


def simplify_contour(contour: np.ndarray, epsilon_ratio: float = 0.02) -> np.ndarray:
    """
    轮廓多边形简化，减少顶点数量
    :param contour: OpenCV 原生轮廓
    :param epsilon_ratio: 简化系数，相对于轮廓周长
    :return: 简化后的轮廓
    """
    closed = True
    eps = epsilon_ratio * cv2.arcLength(contour, closed)
    return cv2.approxPolyDP(contour, eps, closed)


def in_polygon(px: int, py: int, polygon: np.ndarray | list[list[int]]) -> int:
    """
    判断点与多边形位置关系
    :param px: 点 x
    :param py: 点 y
    :param polygon: 顶点集合，list 或数组
    :return: 1 在内部，0 在边上，-1 在外部
    """
    pts = np.array(polygon, dtype=np.int32)
    val = cv2.pointPolygonTest(pts, (float(px), float(py)), measureDist=False)
    return int(val)


def polygon_iou(poly1: np.ndarray, poly2: np.ndarray) -> float:
    """
    纯几何计算多边形 IoU，不创建大图 mask，支持凹多边形
    :param poly1: Nx2 顶点数组
    :param poly2: Nx2 顶点数组
    :return: IoU 0~1
    """
    try:
        p1 = Polygon(poly1)
        p2 = Polygon(poly2)
        if not (p1.is_valid and p2.is_valid):
            return 0.0

        inter = p1.intersection(p2)
        inter_area = inter.area
        a1 = p1.area
        a2 = p2.area
        union_area = a1 + a2 - inter_area
        if union_area <= 1e-9:
            return 0.0
        return float(inter_area / union_area)
    except Exception:
        return 0.0


def largest_contour(mask: np.ndarray) -> np.ndarray | None:
    """
    从分割 mask 提取面积最大的外轮廓
    :param mask: 单通道 mask
    :return: OpenCV contour；无目标返回 None
    """
    if np.all(mask == 0):
        return None
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def mask_center(mask: np.ndarray) -> tuple[float, float] | None:
    """
    mask 最大轮廓质心
    :param mask: 单通道分割 mask
    :return: (cx, cy)，无目标返回 None
    """
    cnt = largest_contour(mask)
    if cnt is None:
        return None
    return contour_centroid(cnt)


def _mid_x_in_polygon(
    points: np.ndarray,
    y_clip_ratio: float,
) -> float | None:
    """
    顶点集合，Y方向掐头去尾后，计算水平边界中点（像素）
    :param points: Nx2 顶点数组
    :param y_clip_ratio: 头尾裁剪比例，0~0.5；例如 0.1 裁掉上下各 10%
    :return: 水平中点；有效点不足返回 None
    """
    if points.shape[0] == 0:
        return None
    ys = points[:, 1]
    y_min = float(np.min(ys))
    y_max = float(np.max(ys))
    dy = y_max - y_min
    if dy < 1e-6:
        return None

    y_low = y_min + y_clip_ratio * dy
    y_high = y_max - y_clip_ratio * dy

    selected = points[(ys >= y_low) & (ys <= y_high)]
    if selected.shape[0] < 2:
        return None

    x_min = float(np.min(selected[:, 0]))
    x_max = float(np.max(selected[:, 0]))
    return (x_min + x_max) / 2.0


def mid_offset_polygon(
    poly_target: np.ndarray,
    poly_ref: np.ndarray,
    y_clip_ratio: float = 0.1,  # Y方向掐头去尾比例
    tolerance: float = 20.0,  # 允许的像素误差
) -> dict[str, Any]:
    """
    基于 polygon 边界中点水平对中，Y 掐头去尾，输出像素偏移
    delta_x = target_mid_x - ref_mid_x
    delta_x > 0：目标在基准右侧
    delta_x < 0：目标在基准左侧
    """
    mid_target = _mid_x_in_polygon(poly_target, y_clip_ratio)
    mid_ref = _mid_x_in_polygon(poly_ref, y_clip_ratio)

    if mid_target is None or mid_ref is None:
        return {
            "ok": False,
            "target_mid_x": None,
            "ref_mid_x": None,
            "delta_x": None,
            "is_centered": False,
        }

    delta_x = mid_target - mid_ref
    is_centered = abs(delta_x) < tolerance

    return {
        "ok": True,
        "target_mid_x": mid_target,
        "ref_mid_x": mid_ref,
        "delta_x": delta_x,
        "is_centered": is_centered,
    }


def _mid_x_in_mask(
    mask: np.ndarray,
    y_clip_ratio: float,
    bbox: tuple[int, int, int, int] | None = None,
) -> float | None:
    """
    mask 前景像素，Y方向裁剪后求水平中点，不区分连通域
    :param mask: 单通道二值 mask
    :param y_clip_ratio: Y 上下裁剪比例 [0,0.5]
    :param bbox: 可选，限定计算区域 (x1, y1, x2, y2)，图像坐标
    :return: 水平中点像素值；无有效点返回 None
    """
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        # 裁剪子图，避免遍历整张大图
        mask_crop = mask[y1:y2, x1:x2]
        ys_local, xs_local = np.where(mask_crop > 0)
        if ys_local.size == 0:
            return None
        # 还原到原图坐标
        ys = ys_local + y1
        xs = xs_local + x1
    else:
        ys, xs = np.where(mask > 0)

    if ys.size == 0:
        return None

    y_min = float(np.min(ys))
    y_max = float(np.max(ys))
    dy = y_max - y_min
    if dy < 1e-6:
        return None

    y_low = y_min + y_clip_ratio * dy
    y_high = y_max - y_clip_ratio * dy

    keep = (ys >= y_low) & (ys <= y_high)
    xs_selected = xs[keep]
    if xs_selected.size == 0:
        return None

    x_min = float(np.min(xs_selected))
    x_max = float(np.max(xs_selected))
    return (x_min + x_max) / 2.0


def mid_offset_mask(
    mask_target: np.ndarray,
    mask_ref: np.ndarray,
    y_clip_ratio: float = 0.1,
    tolerance: float = 20.0,
    bbox_target: tuple[int, int, int, int] | None = None,
    bbox_ref: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """
    基于 mask 前景像素（合并所有连通区域）边界中点水平对中
    支持分别传入 target / ref 的 bbox，限定计算范围，减少无关像素运算
    delta_x = target_mid_x - ref_mid_x
    delta_x > 0：目标在基准右侧
    delta_x < 0：目标在基准左侧
    """
    mid_target = _mid_x_in_mask(mask_target, y_clip_ratio, bbox_target)
    mid_ref = _mid_x_in_mask(mask_ref, y_clip_ratio, bbox_ref)

    if mid_target is None or mid_ref is None:
        return {
            "ok": False,
            "target_mid_x": None,
            "ref_mid_x": None,
            "delta_x": None,
            "is_centered": False,
        }

    delta_x = mid_target - mid_ref
    is_centered = abs(delta_x) < tolerance

    return {
        "ok": True,
        "target_mid_x": mid_target,
        "ref_mid_x": mid_ref,
        "delta_x": delta_x,
        "is_centered": is_centered,
    }
