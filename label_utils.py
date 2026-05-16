"""YOLO 标签读写与归一化坐标转换（单图尺寸一致时，显示坐标与原始图归一化一致）"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

# ---------------------------------------------------------------------------
# 类型别名
# ---------------------------------------------------------------------------
YoloRow = Tuple[int, float, float, float, float]
"""一行完整的 YOLO 标注：(cls, xc, yc, w, h)，坐标均为 [0,1] 归一化。"""

YoloGeom = Tuple[float, float, float, float]
"""YOLO 几何体（不含类别）：(xc, yc, w, h)。"""

CanvasRect = dict
"""Fabric.js rect 字典，含 type/left/top/width/height 等键。"""

# ---------------------------------------------------------------------------
# YOLO 标签文件 读 / 写
# ---------------------------------------------------------------------------


def read_yolo_labels(label_path: Path) -> List[YoloRow]:
    """返回 [(cls, xc, yc, w, h), ...]，均为相对宽高 [0,1] 的浮点。"""
    if not label_path.is_file():
        return []
    rows: List[YoloRow] = []
    try:
        text = label_path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        p = line.split()
        if len(p) < 5:
            continue
        try:
            cls_id = int(float(p[0]))
            xc, yc, w, h = map(float, p[1:5])
        except ValueError:
            continue
        rows.append((cls_id, xc, yc, w, h))
    return rows


def write_yolo_labels(
    label_path: Path,
    boxes: List[YoloRow],
) -> None:
    """boxes: (cls, xc, yc, w, h) 归一化到 [0,1]。"""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for cls_id, xc, yc, w, h in boxes:
        lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
    label_path.write_text("".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 坐标裁剪工具
# ---------------------------------------------------------------------------


def clip_yolo_box(xc: float, yc: float, w: float, h: float) -> YoloGeom:
    """将 YOLO 归一化框裁剪到 [0,1] 范围内，保持中心点不动缩小宽高。"""
    # 中心点裁剪
    xc = max(0.0, min(1.0, xc))
    yc = max(0.0, min(1.0, yc))

    # 宽高裁剪：保证不会超出 [0,1] 边界
    half_w = min(xc, 1.0 - xc, w / 2.0)
    half_h = min(yc, 1.0 - yc, h / 2.0)

    nw = max(1e-6, half_w * 2.0)
    nh = max(1e-6, half_h * 2.0)

    return (xc, yc, nw, nh)


# ---------------------------------------------------------------------------
# YOLO ↔ Canvas 坐标转换
# ---------------------------------------------------------------------------


def yolo_to_canvas_rect(
    xc: float,
    yc: float,
    w: float,
    h: float,
    canvas_w: float,
    canvas_h: float,
    orig_w: int = 0,
    orig_h: int = 0,
    scale: float = 1.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> CanvasRect:
    """将 YOLO 归一化框转为 Fabric.js rect 对象。

    YOLO 坐标相对于原图 (orig_w × orig_h)。
    画布上的图片区域为 (orig_w*scale × orig_h*scale)，并通过
    offset_x / offset_y 居中放置。本函数正确计入缩放与偏移。

    Fabric.js rect：left/top 为左上角，宽高为画布像素。
    """
    # 图片在画布上的实际显示尺寸
    if orig_w > 0 and orig_h > 0 and scale > 0:
        disp_w = orig_w * scale
        disp_h = orig_h * scale
    else:
        # 回退：无偏移时用 canvas 全尺寸（兼容旧调用）
        disp_w = canvas_w
        disp_h = canvas_h
        offset_x = 0.0
        offset_y = 0.0

    cw = w * disp_w
    ch = h * disp_h
    left = (xc - w / 2.0) * disp_w + offset_x
    top = (yc - h / 2.0) * disp_h + offset_y
    return {
        "type": "rect",
        "version": "4.4.0",
        "originX": "left",
        "originY": "top",
        "left": float(left),
        "top": float(top),
        "width": float(cw),
        "height": float(ch),
        "fill": "rgba(255,255,255,0)",
        "stroke": "#16a34a",
        "strokeWidth": 2,
        "angle": 0,
        "scaleX": 1,
        "scaleY": 1,
    }


def canvas_objects_to_yolo_geom(
    objects: list,
    canvas_w: float,
    canvas_h: float,
) -> List[YoloGeom]:
    """从 drawable-canvas 返回的 objects 解析矩形为 (xc, yc, w, h)。

    返回几何信息（不含类别），类别由 UI 侧的 box_classes 单独管理。
    """
    out: List[YoloGeom] = []
    if not objects:
        return out
    for obj in objects:
        if obj.get("type") != "rect":
            continue
        left = float(obj.get("left", 0))
        top = float(obj.get("top", 0))
        obj_w = float(obj.get("width", 0))
        obj_h = float(obj.get("height", 0))
        if obj_w <= 1 or obj_h <= 1:
            continue

        xc = (left + obj_w / 2.0) / canvas_w
        yc = (top + obj_h / 2.0) / canvas_h
        nw = obj_w / canvas_w
        nh = obj_h / canvas_h

        out.append(clip_yolo_box(xc, yc, nw, nh))
    return out


def canvas_objects_to_yolo(
    objects: list,
    canvas_w: float,
    canvas_h: float,
    default_class: int,
) -> List[YoloRow]:
    """解析 canvas objects 为完整 YOLO 行，统一使用 default_class。

    需要为每个框单独指定类别时请使用 canvas_objects_to_yolo_geom + 外部映射。
    """
    rows: List[YoloRow] = []
    for xc, yc, w, h in canvas_objects_to_yolo_geom(objects, canvas_w, canvas_h):
        rows.append((default_class, xc, yc, w, h))
    return rows


def adjust_yolo_for_canvas_offset(
    geom_list: List[YoloGeom],
    canvas_w: float,
    canvas_h: float,
    orig_w: int,
    orig_h: int,
    scale: float,
    offset_x: float,
    offset_y: float,
) -> List[YoloGeom]:
    """将画布归一化坐标转换回原始图片的归一化坐标。

    canvas 可能包含灰色填充区域（图片居中缩放），此函数消除填充偏移，
    使坐标相对于原始图片区域归一化。
    """
    if not geom_list:
        return []

    img_area_w = orig_w * scale
    img_area_h = orig_h * scale
    if img_area_w <= 0 or img_area_h <= 0:
        return list(geom_list)

    adjusted: List[YoloGeom] = []
    for xc, yc, w, h in geom_list:
        # 将画布坐标转换到图片区域坐标（像素）
        px_x = xc * canvas_w - offset_x
        px_y = yc * canvas_h - offset_y
        px_w = w * canvas_w
        px_h = h * canvas_h

        # 转为图片区域归一化
        rel_xc = px_x / img_area_w
        rel_yc = px_y / img_area_h
        rel_w = px_w / img_area_w
        rel_h = px_h / img_area_h

        adjusted.append(clip_yolo_box(rel_xc, rel_yc, rel_w, rel_h))

    return adjusted


# ---------------------------------------------------------------------------
# YOLO ↔ xyxy 转换
# ---------------------------------------------------------------------------


def yolo_box_to_xyxy(
    xc: float, yc: float, w: float, h: float
) -> Tuple[float, float, float, float]:
    """YOLO (xc, yc, w, h) → (x1, y1, x2, y2)，均为归一化坐标。"""
    x1 = xc - w / 2.0
    y1 = yc - h / 2.0
    x2 = xc + w / 2.0
    y2 = yc + h / 2.0
    return x1, y1, x2, y2


# ---------------------------------------------------------------------------
# IoU 与去重
# ---------------------------------------------------------------------------


def yolo_iou(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    """计算两个 YOLO 归一化框的 IoU。a/b 为 (xc, yc, w, h)。"""
    ax1, ay1, ax2, ay2 = yolo_box_to_xyxy(*a)
    bx1, by1, bx2, by2 = yolo_box_to_xyxy(*b)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = a_area + b_area - inter
    if denom <= 0:
        return 0.0
    return inter / denom


def dedupe_by_iou(
    existing: List[Tuple[float, float, float, float]],
    candidates: List[Tuple[float, float, float, float]],
    iou_thresh: float = 0.8,
) -> List[Tuple[float, float, float, float]]:
    """从 candidates 中过滤掉与 existing 任一框 IoU > 阈值的候选框。

    注意：此函数会**修改** existing（将保留的候选框追加进去）。
    """
    kept: List[Tuple[float, float, float, float]] = []
    for c in candidates:
        dup = False
        for e in existing:
            if yolo_iou(e, c) >= iou_thresh:
                dup = True
                break
        if not dup:
            kept.append(c)
            existing.append(c)
    return kept
