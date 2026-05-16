"""使用 Ultralytics YOLO 对图片批量推理，输出 YOLO 格式标签（船只：可用 COCO 类别 boat 或自定义模型）。"""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from label_utils import write_yolo_labels, YoloRow

# COCO 80 类中 boat 的类别 id
COCO_BOAT_CLASS_ID = 8

# ---------------------------------------------------------------------------
# 模型缓存（避免重复加载，节省显存和启动时间）
# ---------------------------------------------------------------------------

_model_cache: dict[str, Any] = {}


def get_model(model_path: str = "yolov8n.pt"):
    """获取 YOLO 模型（基于路径的模块级缓存）。"""
    if model_path not in _model_cache:
        from ultralytics import YOLO

        _model_cache[model_path] = YOLO(model_path)
    return _model_cache[model_path]


def clear_model_cache() -> None:
    """显式清理模型缓存（释放显存）。"""
    _model_cache.clear()


# ---------------------------------------------------------------------------
# 坐标向量化转换
# ---------------------------------------------------------------------------


def xyxy_to_yolo(
    xyxy: np.ndarray,
    img_w: int,
    img_h: int,
    class_ids: np.ndarray,
) -> List[YoloRow]:
    """xyxy: (n, 4) 像素坐标 → YOLO 归一化行列表。使用向量化操作加速。"""
    if len(xyxy) == 0:
        return []

    x1, y1, x2, y2 = xyxy[:, 0], xyxy[:, 1], xyxy[:, 2], xyxy[:, 3]
    bw = np.maximum(1.0, x2 - x1)
    bh = np.maximum(1.0, y2 - y1)
    xc = np.clip((x1 + x2) / 2.0 / img_w, 0.0, 1.0)
    yc = np.clip((y1 + y2) / 2.0 / img_h, 0.0, 1.0)
    w = np.clip(bw / img_w, 1e-6, 1.0)
    h = np.clip(bh / img_h, 1e-6, 1.0)

    return [
        (int(class_ids[i]), float(xc[i]), float(yc[i]), float(w[i]), float(h[i]))
        for i in range(len(xyxy))
    ]


# ---------------------------------------------------------------------------
# 推理入口
# ---------------------------------------------------------------------------


def _run_predict(
    model: Any,
    source: Any,
    conf: float,
    imgsz: int,
) -> Any:
    """对模型进行推理，带基本异常保护。"""
    try:
        return model.predict(source=source, conf=conf, imgsz=imgsz, verbose=False)
    except Exception:
        return []


def auto_annotate_folder(
    images_dir: Path,
    labels_dir: Path,
    model_path: str = "yolov8n.pt",
    use_coco_boat_only: bool = True,
    output_class_id: int = 0,
    conf: float = 0.25,
    imgsz: int = 640,
    batch_size: int = 8,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[int, int]:
    """遍历 images_dir 下常见图片后缀，写入 labels_dir/<stem>.txt。

    若 use_coco_boat_only 且权重为 COCO 预训练，则只保留 boat (class 8)，
    并映射为 output_class_id。

    返回 (成功写入的图片数, 总图片数)。
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in exts and p.is_file()
    )
    if not images:
        return 0, 0

    model = get_model(model_path)
    labels_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    n = len(images)

    for batch_start in range(0, n, batch_size):
        batch_end = min(batch_start + batch_size, n)
        batch_paths = images[batch_start:batch_end]
        batch_str_paths = [str(p) for p in batch_paths]

        results = _run_predict(model, batch_str_paths, conf, imgsz)
        # 确保 results 为可迭代列表（部分 ultralytics 版本对单图可能返回 Results 对象）
        if results is None:
            results = []
        if not isinstance(results, (list, tuple)):
            results = [results]

        # 补齐结果与输入数量不一致的情况（个别图片解码失败时可能缺项）
        n_results = min(len(results), len(batch_paths))

        for idx in range(n_results):
            img_path = batch_paths[idx]
            r0 = results[idx]
            if progress_cb:
                progress_cb(batch_start + idx + 1, n, img_path.name)

            try:
                _process_single_result(
                    r0, img_path, labels_dir,
                    use_coco_boat_only, output_class_id,
                )
                ok += 1
            except Exception as exc:
                # 单张失败不中断整批：写入空标签以便后续手工标注
                write_yolo_labels(labels_dir / f"{img_path.stem}.txt", [])
                ok += 1
                print(f"[auto_annotate] 跳过 {img_path.name}: {exc}")

        # 若结果数量少于输入（最后一批或部分图片失败），补齐未处理图片的空标签
        for idx in range(n_results, len(batch_paths)):
            img_path = batch_paths[idx]
            write_yolo_labels(labels_dir / f"{img_path.stem}.txt", [])

    return ok, n


def _process_single_result(
    r0: Any,
    img_path: Path,
    labels_dir: Path,
    use_coco_boat_only: bool,
    output_class_id: int,
) -> None:
    """处理单张图片的推理结果，写入 YOLO 标签文件。"""
    label_path = labels_dir / f"{img_path.stem}.txt"

    if r0 is None:
        write_yolo_labels(label_path, [])
        return

    boxes = getattr(r0, "boxes", None)
    if boxes is None:
        write_yolo_labels(label_path, [])
        return

    try:
        n_det = len(boxes)
    except Exception:
        write_yolo_labels(label_path, [])
        return
    if n_det == 0:
        write_yolo_labels(label_path, [])
        return

    _xyxy = getattr(boxes, "xyxy", None)
    _cls = getattr(boxes, "cls", None)
    if _xyxy is None or _cls is None:
        write_yolo_labels(label_path, [])
        return

    try:
        xyxy = _xyxy.cpu().numpy()
        cls_arr = _cls.cpu().numpy().astype(int)
    except Exception:
        write_yolo_labels(label_path, [])
        return

    # 安全获取原图尺寸（orig_shape 可能为 None / tensor / tuple / property）
    try:
        _shape = getattr(r0, "orig_shape", None)
        if _shape is None:
            write_yolo_labels(label_path, [])
            return
        h = int(_shape[0])
        w = int(_shape[1])
    except Exception:
        traceback.print_exc()
        write_yolo_labels(label_path, [])
        return

    if use_coco_boat_only:
        mask = cls_arr == COCO_BOAT_CLASS_ID
        xyxy = xyxy[mask]
        cls_arr = np.full(len(xyxy), output_class_id)

    yolo_rows = xyxy_to_yolo(xyxy, w, h, cls_arr)
    write_yolo_labels(label_path, yolo_rows)


def predict_image_yolo(
    image_path: Path,
    model_path: str = "yolov8n.pt",
    use_coco_boat_only: bool = True,
    output_class_id: int = 0,
    conf: float = 0.25,
    imgsz: int = 640,
) -> List[YoloRow]:
    """对单张图片推理，返回 YOLO 行列表 [(cls, xc, yc, w, h), ...]."""
    model = get_model(model_path)
    results = _run_predict(model, str(image_path), conf, imgsz)
    if not results:
        return []
    if not isinstance(results, (list, tuple)):
        results = [results]

    r0 = results[0] if len(results) > 0 else None
    if r0 is None:
        return []

    boxes = getattr(r0, "boxes", None)
    if boxes is None:
        return []
    try:
        if len(boxes) == 0:
            return []
    except Exception:
        return []

    _xyxy = getattr(boxes, "xyxy", None)
    _cls = getattr(boxes, "cls", None)
    if _xyxy is None or _cls is None:
        return []

    try:
        xyxy = _xyxy.cpu().numpy()
        cls_arr = _cls.cpu().numpy().astype(int)
        _shape = getattr(r0, "orig_shape", None)
        if _shape is None:
            return []
        h = int(_shape[0])
        w = int(_shape[1])
    except Exception:
        return []

    if use_coco_boat_only:
        mask = cls_arr == COCO_BOAT_CLASS_ID
        xyxy = xyxy[mask]
        cls_arr = np.full(len(xyxy), output_class_id)

    return xyxy_to_yolo(xyxy, w, h, cls_arr)
