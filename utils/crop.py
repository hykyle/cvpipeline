import cv2
import numpy as np
from shapely.geometry import Polygon


def crop_roi(
    image: np.ndarray,
    roi_norm: tuple[float, float, float, float],
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """
    归一化ROI矩形裁剪，无扩框
    :param image: 原图HWC/HW
    :param roi_norm: 归一化roi(nx1,ny1,nx2,ny2),值域[0,1]
    :return: (crop_img, (x1,y1,x2,y2))
    """
    h, w = image.shape[:2]
    nx1, ny1, nx2, ny2 = roi_norm

    x1 = int(np.clip(nx1 * w, 0, w))
    y1 = int(np.clip(ny1 * h, 0, h))
    x2 = int(np.clip(nx2 * w, 0, w))
    y2 = int(np.clip(ny2 * h, 0, h))

    if x2 <= x1 or y2 <= y1:
        return image, (0, 0, w, h)

    crop_img = image[y1:y2, x1:x2]
    return crop_img, (x1, y1, x2, y2)


def crop_zones(
    image: np.ndarray,
    zones: list[list[list[float]]] | None,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """
    多个归一化多边形zones合并裁剪
    - zones:[[[x,y],...],...]归一化坐标0~1
    - 取全部多边形合并外包围盒做切片
    - 包围盒内：所有zone多边形内部保留原图，其余填充YOLO灰(114,114,114)
    - 返回(子图,(x1,y1,x2,y2))，子图是切片视图，不主动copy
    """
    if not zones:
        h, w = image.shape[:2]
        return image, (0, 0, w, h)

    h, w = image.shape[:2]
    poly_pixels: list[np.ndarray] = []
    all_bounds = []

    # 遍历每一个归一化多边形转为像素坐标
    for poly_norm in zones:
        pts = np.array(poly_norm, dtype=np.float32)
        pts[:, 0] = np.clip(pts[:, 0] * w, 0, w)
        pts[:, 1] = np.clip(pts[:, 1] * h, 0, h)
        poly_pixels.append(pts)
        b = Polygon(pts).bounds  # 使用shapely求多边形包围盒
        all_bounds.append(b)

    # 计算全局合并外包围盒
    bounds_arr = np.array(all_bounds, dtype=np.float32)
    x1f = bounds_arr[:, 0].min()
    y1f = bounds_arr[:, 1].min()
    x2f = bounds_arr[:, 2].max()
    y2f = bounds_arr[:, 3].max()

    # floor取左边界、ceil取右边界，再clip钳位到图像范围
    x1 = int(np.clip(np.floor(x1f), 0, w))
    y1 = int(np.clip(np.floor(y1f), 0, h))
    x2 = int(np.clip(np.ceil(x2f), 0, w))
    y2 = int(np.clip(np.ceil(y2f), 0, h))

    # 边界无效（宽或高<=0），返回原图+全图bbox
    if x2 <= x1 or y2 <= y1:
        return image, (0, 0, w, h)

    # 按合并外包围盒切片，得到子图视图，左闭右开
    sub = image[y1:y2, x1:x2]
    sh, sw = sub.shape[:2]

    # 初始化mask，0为无效区域，后续多边形填充255
    mask = np.zeros((sh, sw), dtype=np.uint8)

    # 逐个多边形转换为子图局部坐标，填充mask
    for poly in poly_pixels:
        # 减去裁剪偏移，把原图像素坐标转为子图局部坐标
        local_p = poly - np.array([[x1, y1]], dtype=poly.dtype)
        local_p = local_p.astype(np.int32)
        cv2.fillPoly(mask, [local_p], 255)

    # 区分灰度图/彩色图，选择填充灰色
    fill_color = 114 if image.ndim == 2 else (114, 114, 114)

    # 子图上mask=0的填充灰色；mask=255保留原图
    sub[mask == 0] = fill_color
    return sub, (x1, y1, x2, y2)


def crop_bbox(
    image: np.ndarray,
    xyxy: tuple[int, int, int, int],
    expand: float = 1.0,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """
    按矩形 bbox 裁剪，纯矩形切片
    :param image: 原图
    :param xyxy: (x1, y1, x2, y2) 浮点检测框
    :param expand: 扩框系数，默认 1.15
    :return: (crop_img, (nx1, ny1, nx2, ny2))；框无效返回 None
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = xyxy

    bw = x2 - x1
    bh = y2 - y1
    pad_w = bw * (expand - 1.0) / 2
    pad_h = bh * (expand - 1.0) / 2

    nx1 = max(0, int(round(x1 - pad_w)))
    ny1 = max(0, int(round(y1 - pad_h)))
    nx2 = min(w, int(round(x2 + pad_w)))
    ny2 = min(h, int(round(y2 + pad_h)))

    if nx2 <= nx1 or ny2 <= ny1:
        return image, (0, 0, w, h)

    # np切片区间是左闭、右开
    crop_img = image[ny1:ny2, nx1:nx2]
    return crop_img, (nx1, ny1, nx2, ny2)


def crop_polygon(
    image: np.ndarray,
    poly: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int]]:
    """
    按多边形外切包围盒裁剪；包围盒内、多边形外部填充YOLO标准灰 (114,114,114);
    多边形完全出界：返回原图 + 偏移 (0,0);
    :param image: 原图 HWC / HW
    :param poly: Nx2 多边形顶点，像素坐标
    """
    h, w = image.shape[:2]
    x1f, y1f, x2f, y2f = Polygon(poly).bounds
    x1 = int(np.floor(x1f))
    y1 = int(np.floor(y1f))
    x2 = int(np.ceil(x2f))
    y2 = int(np.ceil(y2f))

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)

    if x2 <= x1 or y2 <= y1:
        return image, (0, 0)

    sub = image[y1:y2, x1:x2].copy()

    poly_local = poly - np.array([[x1, y1]], dtype=poly.dtype)
    poly_local = poly_local.astype(np.int32)

    sh, sw = sub.shape[:2]
    mask = np.zeros((sh, sw), dtype=np.uint8)
    cv2.fillPoly(mask, [poly_local], 255)

    fill_color = 114 if image.ndim == 2 else (114, 114, 114)
    sub[mask == 0] = fill_color
    return sub, (x1, y1)
