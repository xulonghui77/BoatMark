"""
船只 YOLO 标注工具：自动检测 + 画布手改 + YOLO txt 导出。
运行: streamlit run app.py

══════════════════════════════════════════════════════════════
  使用说明
══════════════════════════════════════════════════════════════

▶ 启动
  streamlit run app.py
  浏览器访问 http://localhost:8501

▶ 基本工作流
  1. 左侧边栏填写「图片文件夹路径」
  2. 点击「刷新图片列表」
  3.（可选）点击「对全部图片自动标注」批量推理
  4. 中部分别对每张图补充/调整画框
  5. 右侧为每个框选择类别
  6. 勾选「我已确认」→ 点击「确认并保存」（自动跳下一张）

▶ 键盘快捷键
  A / D          上一张 / 下一张
  W / E          新增框模式 / 编辑框模式
  1 - 9          快速切换默认类别（对应类别 0-8）
  Delete         删除当前图片最后一个框
  Ctrl+S         确认并保存

  注意：输入框（如路径、类别名称）获得焦点时快捷键自动禁用。

▶ 画布操作
  ┌─────────────────────────────────────────────────┐
  │ 新增框模式 (W)  │  在图上拖拽绘制矩形标注框        │
  │ 编辑框模式 (E)  │  选中框后拖拽移动／四角缩放       │
  └─────────────────────────────────────────────────┘
  新画框默认类别：侧边栏「新画框默认类别」设置，或按 1-9 临时切换。
  画布左上角显示当前生效的默认类别。

▶ 自动标注
  方式一：侧边栏「对全部图片自动标注」→ 批量推理整个文件夹
  方式二：右侧「自动推理当前图（追加到画布）」→ 仅当前图，
         与已有框 IoU 去重后追加，不覆盖手动调整的框

▶ 类别管理
  - 侧边栏「船只类别列表」：一行一个名称，行号 = 类别 ID
  - 右侧每个框有独立下拉选择框，可单独修改类别
  - 按 1-9 键快速切换新框的默认类别
  - 右侧面板显示当前图各类别框数量统计

▶ 保存策略
  - 手动保存：勾选「我已确认」→ 点击「确认并保存」(Ctrl+S)
  - 自动保存：侧边栏勾选「切换图片时自动保存」→ 按 A/D 或
    点击上一张/下一张时自动写入，无需手动确认
  - 保存后自动跳转下一张未标注图片

▶ 导出
  侧边栏底部「批量导出」支持三种格式：
  - YOLO：class xc yc w h（归一化坐标）
  - XML(PascalVOC)：与 labelImg 兼容
  - JSON：包含原始尺寸、xyxy 和 yolo 两种坐标

▶ 配置持久化
  侧边栏「保存设置到 config.json」→ 路径、模型、类别等参数
  下次启动自动加载。

══════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from label_utils import (
    adjust_yolo_for_canvas_offset,
    canvas_objects_to_yolo_geom,
    dedupe_by_iou,
    read_yolo_labels,
    write_yolo_labels,
    yolo_to_canvas_rect,
    YoloGeom,
    YoloRow,
)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

IMG_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CANVAS_VERSION: str = "4.4.0"
CANVAS_W: int = 800
CANVAS_H: int = 600


# ---------------------------------------------------------------------------
# 键盘快捷键 — JavaScript 注入
# ---------------------------------------------------------------------------


def _inject_keyboard_shortcuts() -> None:
    """注入键盘快捷键监听 + 隐藏触发按钮。

    JS 监听 keydown → 设 query_params + dispatchEvent(MouseEvent) 点按钮 →
    Streamlit 自动 rerun → Python 读 query_params 处理。
    使用 st.html(unsafe_allow_javascript=True)，Streamlit 1.56+ 兼容。
    """
    # 隐藏的触发按钮（JS dispatchEvent(MouseEvent) 点击 → rerun）
    st.button("kb_trigger", key="_kb_btn")

    st.html(
        """
        <script>
        (function() {
            if (window.__kb_handler) {
                document.removeEventListener('keydown', window.__kb_handler);
            }
            window.__kb_handler = function(e) {
                var tag = (e.target.tagName || '').toLowerCase();
                if (tag === 'input' || tag === 'textarea' || e.target.isContentEditable)
                    return;

                var key = e.key.toLowerCase();
                var action = null;

                if (key === 'a' && !e.ctrlKey && !e.metaKey) action = 'prev';
                else if (key === 'd' && !e.ctrlKey && !e.metaKey) action = 'next';
                else if (key === 'w' && !e.ctrlKey && !e.metaKey) action = 'mode_rect';
                else if (key === 'e' && !e.ctrlKey && !e.metaKey) action = 'mode_transform';
                else if (key === 'delete') action = 'delete_box';
                else if (key === 's' && (e.ctrlKey || e.metaKey)) action = 'save';
                else if (key >= '1' && key <= '9' && !e.ctrlKey && !e.metaKey) action = 'class_' + key;

                if (action) {
                    e.preventDefault();
                    e.stopPropagation();

                    var url = new URL(window.location.href);
                    url.searchParams.set('kb', action);
                    url.searchParams.set('_ts', Date.now().toString());
                    window.history.pushState({kb: action}, '', url.toString());

                    // 点按钮触发 Streamlit rerun（React 兼容：MouseEvent + bubbles）
                    setTimeout(function() {
                        var buttons = document.querySelectorAll('button');
                        for (var i = 0; i < buttons.length; i++) {
                            if (buttons[i].textContent.trim() === 'kb_trigger') {
                                ['mousedown', 'mouseup', 'click'].forEach(function(t) {
                                    buttons[i].dispatchEvent(
                                        new MouseEvent(t, { bubbles: true, cancelable: true })
                                    );
                                });
                                console.log('[kb] dispatched to kb_trigger');
                                return;
                            }
                        }
                        console.log('[kb] kb_trigger button NOT found among', buttons.length, 'buttons');
                    }, 200);
                }
            };
            document.addEventListener('keydown', window.__kb_handler);
            console.log('[kb] handler installed');
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def _consume_keyboard_action() -> str | None:
    """从 query params 读取键盘动作（JS 写入，rerun 后 Python 读取）。

    用 _kb_last_val 防止重复消费同一动作。
    """
    action = st.query_params.get("kb")
    ts = st.query_params.get("_ts", "")
    if not action:
        return None
    key = f"{action}_{ts}"
    last = st.session_state.get("_kb_last_val", "")
    if key == last:
        return None
    st.session_state["_kb_last_val"] = key
    # 清除 query params
    st.query_params.pop("kb", None)
    st.query_params.pop("_ts", None)
    return str(action)


# ---------------------------------------------------------------------------
# Config 持久化
# ---------------------------------------------------------------------------


def _load_config(cfg_path: Path) -> dict[str, Any]:
    if not cfg_path.is_file():
        return {}
    try:
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_config(cfg_path: Path, cfg: dict[str, Any]) -> None:
    """原子写入：先写临时文件，成功后再替换。"""
    tmp = cfg_path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tmp.replace(cfg_path)


# ---------------------------------------------------------------------------
# 文件系统工具
# ---------------------------------------------------------------------------


def _list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS and p.is_file()
    )


def _labels_exist_for_image(labels_dir: Path, img_path: Path) -> bool:
    return (labels_dir / f"{img_path.stem}.txt").is_file()


def _count_classes_in_folder(labels_dir: Path) -> dict[int, int]:
    counts: dict[int, int] = {}
    if not labels_dir.is_dir():
        return counts
    for p in labels_dir.iterdir():
        if p.suffix.lower() != ".txt" or not p.is_file():
            continue
        for cls_id, *_ in read_yolo_labels(p):
            counts[int(cls_id)] = counts.get(int(cls_id), 0) + 1
    return counts


def _calculate_annotation_progress(images_dir: Path, labels_dir: Path) -> dict:
    """返回已标注/未标注/总图片数及进度百分比。"""
    img_list = _list_images(images_dir)
    total = len(img_list)
    if total == 0:
        return {"total": 0, "annotated": 0, "unannotated": 0, "progress": 0.0}

    annotated = sum(
        1 for p in img_list if _labels_exist_for_image(labels_dir, p)
    )
    unannotated = total - annotated
    progress = (annotated / total) * 100

    return {
        "total": total,
        "annotated": annotated,
        "unannotated": unannotated,
        "progress": progress,
    }


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------


def _export_pascal_voc_xml(
    out_dir: Path,
    image_path: Path,
    boxes: list[YoloRow],
    class_names: list[str],
) -> None:
    import xml.etree.ElementTree as ET

    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        w, h = im.size

    ann = ET.Element("annotation")
    ET.SubElement(ann, "filename").text = image_path.name
    size = ET.SubElement(ann, "size")
    ET.SubElement(size, "width").text = str(w)
    ET.SubElement(size, "height").text = str(h)
    ET.SubElement(size, "depth").text = "3"

    for cls_id, xc, yc, bw, bh in boxes:
        x1 = int((xc - bw / 2.0) * w)
        y1 = int((yc - bh / 2.0) * h)
        x2 = int((xc + bw / 2.0) * w)
        y2 = int((yc + bh / 2.0) * h)
        obj = ET.SubElement(ann, "object")
        name = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
        ET.SubElement(obj, "name").text = name
        bnd = ET.SubElement(obj, "bndbox")
        ET.SubElement(bnd, "xmin").text = str(max(0, min(w - 1, x1)))
        ET.SubElement(bnd, "ymin").text = str(max(0, min(h - 1, y1)))
        ET.SubElement(bnd, "xmax").text = str(max(0, min(w - 1, x2)))
        ET.SubElement(bnd, "ymax").text = str(max(0, min(h - 1, y2)))

    tree = ET.ElementTree(ann)
    tree.write(
        str(out_dir / f"{image_path.stem}.xml"),
        encoding="utf-8",
        xml_declaration=True,
    )


def _export_simple_json(
    out_dir: Path,
    image_path: Path,
    boxes: list[YoloRow],
    class_names: list[str],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        w, h = im.size

    items = []
    for cls_id, xc, yc, bw, bh in boxes:
        items.append(
            {
                "class_id": int(cls_id),
                "class_name": (
                    class_names[cls_id]
                    if 0 <= cls_id < len(class_names)
                    else str(cls_id)
                ),
                "yolo": {"xc": xc, "yc": yc, "w": bw, "h": bh},
                "xyxy": {
                    "x1": (xc - bw / 2.0) * w,
                    "y1": (yc - bh / 2.0) * h,
                    "x2": (xc + bw / 2.0) * w,
                    "y2": (yc + bh / 2.0) * h,
                },
            }
        )
    payload = {
        "image": {"file": image_path.name, "width": w, "height": h},
        "boxes": items,
    }
    (out_dir / f"{image_path.stem}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# 图片缩放适配
# ---------------------------------------------------------------------------


def _fit_image(im: Image.Image, max_side: int = 900) -> tuple[Image.Image, float]:
    """保持宽高比缩放，最大边不超过 max_side。"""
    w, h = im.size
    scale = min(max_side / max(w, h), 1.0)
    if scale >= 1.0:
        return im, 1.0
    nw, nh = int(w * scale), int(h * scale)
    return im.resize((nw, nh), Image.Resampling.LANCZOS), scale


def _fit_to_canvas(
    im: Image.Image, canvas_w: int = CANVAS_W, canvas_h: int = CANVAS_H
) -> tuple[Image.Image, float, int, int]:
    """将图片适配到固定画布大小，保持宽高比，空白处填充灰色。

    Returns:
        (适配后的画布图片, 缩放比例, offset_x, offset_y)
    """
    orig_w, orig_h = im.size

    scale = min(canvas_w / orig_w, canvas_h / orig_h)
    scaled_w = int(orig_w * scale)
    scaled_h = int(orig_h * scale)

    scaled_im = im.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(245, 245, 245))
    offset_x = (canvas_w - scaled_w) // 2
    offset_y = (canvas_h - scaled_h) // 2
    canvas.paste(scaled_im, (offset_x, offset_y))

    return canvas, scale, offset_x, offset_y


# ---------------------------------------------------------------------------
# Canvas 初始 drawing 构建 & 解析
# ---------------------------------------------------------------------------

# 框颜色调色板（10 色，用于画布与类别选择器视觉一一对应）
BOX_COLORS: list[str] = [
    "#2563eb",  # blue-600
    "#dc2626",  # red-600
    "#16a34a",  # green-600
    "#ca8a04",  # yellow-600
    "#9333ea",  # purple-600
    "#0891b2",  # cyan-600
    "#d97706",  # orange-600
    "#4f46e5",  # indigo-600
    "#65a30d",  # lime-600
    "#db2777",  # pink-600
]


def _build_initial_drawing(
    rows: list[YoloRow],
    canvas_w: float,
    canvas_h: float,
    orig_w: int = 0,
    orig_h: int = 0,
    scale: float = 1.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    highlight_index: int | None = None,
) -> dict | None:
    if not rows:
        return None
    objects = []
    for idx, (_cls, xc, yc, w, h) in enumerate(rows):
        rect = yolo_to_canvas_rect(
            xc, yc, w, h, canvas_w, canvas_h,
            orig_w=orig_w, orig_h=orig_h, scale=scale,
            offset_x=offset_x, offset_y=offset_y,
        )
        color = BOX_COLORS[idx % len(BOX_COLORS)]
        if idx == highlight_index:
            rect["stroke"] = "#f59e0b"
            rect["strokeWidth"] = 4
            rect["fill"] = "rgba(245,158,11,0.15)"
        else:
            rect["stroke"] = color
            rect["fill"] = f"rgba({_hex_to_rgb(color)}, 0.08)"
        objects.append(rect)
    return {"version": CANVAS_VERSION, "objects": objects}


def _hex_to_rgb(hex_color: str) -> str:
    """#rrggbb → rrr,ggg,bbb（用于 rgba() 构造）。"""
    h = hex_color.lstrip("#")
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    return f"{r},{g},{b}"


def _parse_canvas_json(raw: Any) -> list | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            st.warning("画布数据解析失败，请重试。")
            return None
    else:
        data = raw
    if not isinstance(data, dict):
        return None
    objs = data.get("objects")
    if objs is None:
        return None
    return objs


def _obj_sig(obj: dict) -> tuple[int, int, int, int]:
    """返回 rect 对象的位置-尺寸整数签名，用于跨位置匹配。"""
    return (
        round(float(obj.get("left", 0))),
        round(float(obj.get("top", 0))),
        round(float(obj.get("width", 0))),
        round(float(obj.get("height", 0))),
    )


def _detect_selected_by_order(
    prev_objs: list[dict] | None,
    curr_objs: list[dict],
) -> int | None:
    """通过数组顺序变化检测选中框。

    Fabric.js 选中框时会将其提升到 `_objects` 数组末尾（bring-to-front）。
    对比 prev→curr：若末尾对象原位于其他位置，返回该对象在 prev_objs 中的索引。
    """
    n = len(curr_objs)
    if n <= 1:
        return None
    if prev_objs is None:
        return None
    last_sig = _obj_sig(curr_objs[-1])
    limit = min(n - 1, len(prev_objs))
    for i in range(limit):
        if _obj_sig(prev_objs[i]) == last_sig:
            return i
    return None


def _detect_changed_box(
    prev_objs: list[dict] | None,
    curr_objs: list[dict],
) -> int | None:
    """检测用户拖拽了哪个框（位置/尺寸变化），返回变化框在 curr_objs 中的索引。

    仅当恰好一个框变化时返回其索引，否则返回 None。
    """
    if prev_objs is None:
        return None
    if len(prev_objs) != len(curr_objs):
        return None

    # 策略 1：顺序变化（纯选中）
    # 注意：这里只返回 canvas 数组索引，调用方需要转换为 rows_view 索引
    changed: list[int] = []
    for i in range(len(curr_objs)):
        a = prev_objs[i]
        b = curr_objs[i]
        if a.get("type") != "rect" or b.get("type") != "rect":
            continue
        if (
            abs(float(a.get("left", 0)) - float(b.get("left", 0))) > 0.5
            or abs(float(a.get("top", 0)) - float(b.get("top", 0))) > 0.5
            or abs(float(a.get("width", 0)) - float(b.get("width", 0))) > 0.5
            or abs(float(a.get("height", 0)) - float(b.get("height", 0))) > 0.5
        ):
            changed.append(i)

    return changed[0] if len(changed) == 1 else None


def _match_objs_to_rows(
    objs: list[dict],
    rows_view: list[YoloRow],
    canvas_w: float,
    canvas_h: float,
) -> list[int]:
    """将 canvas JSON 对象按坐标匹配到 rows_view 中的索引。

    Returns:
        list[int]  长度 = len(objs)，每个值是对应 rows_view 的索引，
                   -1 表示新增框（无匹配）。
    """
    if not objs:
        return []
    result: list[int] = []
    for obj in objs:
        obj_left = float(obj.get("left", 0))
        obj_top = float(obj.get("top", 0))
        obj_w = float(obj.get("width", 0))
        obj_h = float(obj.get("height", 0))

        best_idx = -1
        best_dist = float("inf")
        for j, (_cls, xc, yc, w, h) in enumerate(rows_view):
            row_left = (xc - w / 2.0) * canvas_w
            row_top = (yc - h / 2.0) * canvas_h
            row_w = w * canvas_w
            row_h = h * canvas_h
            dist = (
                abs(obj_left - row_left)
                + abs(obj_top - row_top)
                + abs(obj_w - row_w)
                + abs(obj_h - row_h)
            )
            if dist < best_dist:
                best_dist = dist
                best_idx = j
        # 总距离 < 300 画布像素视为同一框（足以涵盖单次拖拽）
        result.append(best_idx if best_dist < 300 else -1)
    return result


# ---------------------------------------------------------------------------
# Apple‑style UI 辅助
# ---------------------------------------------------------------------------


def _apple_card(title: str, subtitle: str = "") -> str:
    """生成 Apple 风格卡片的 HTML。"""
    html = (
        '<div style="background-color:#f5f5f7;border-radius:12px;padding:24px;'
        'margin-bottom:24px;box-shadow:0 2px 8px rgba(0,0,0,0.05);">'
        f'<h2 style="color:#1d1d1f;font-size:20px;font-weight:600;'
        f'margin-bottom:{"8px" if subtitle else "0"};margin-top:0;">{title}</h2>'
    )
    if subtitle:
        html += (
            f'<p style="color:#6e6e73;font-size:14px;margin:0;">{subtitle}</p>'
        )
    html += "</div>"
    return html


def _apple_card_md(title: str, subtitle: str = "") -> None:
    """渲染 Apple 风格卡片到 st.markdown。"""
    st.markdown(_apple_card(title, subtitle), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state 初始化
# ---------------------------------------------------------------------------


def _init_session(cfg: dict[str, Any]) -> None:
    defaults: dict[str, Any] = {
        "img_index": 0,
        "canvas_tick": 0,
        "_working_rows": {},      # {stem: [(cls,xc,yc,w,h), ...]}  唯一数据源
        "mode": "新增框（画矩形）",
        "highlighted_box": {},   # {stem: int|None}  当前高亮的框索引
        "_last_class": None,     # labelImg: 记住上次使用的类别
        "auto_save": False,      # labelImg: 切换图片时自动保存
        "_kb_last_val": "",      # 上次处理的快捷键值
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if "cfg_loaded" not in st.session_state:
        st.session_state.cfg_loaded = True
        if "img_index" in cfg:
            try:
                st.session_state.img_index = int(cfg["img_index"])
            except (ValueError, TypeError):
                pass


# ---------------------------------------------------------------------------
# Session state — 缓存清理
# ---------------------------------------------------------------------------


def _cleanup_stale_session_keys(valid_stems: set[str]) -> None:
    """移除 session_state 中图片已不存在的旧缓存键，防止无限膨胀。"""
    prefixes = (
        "orig_size_", "scale_", "offset_",
        "_prev_objs_", "_last_tick_", "_cached_initial_",
    )
    keys_to_del: list[str] = []
    for key in st.session_state:
        for prefix in prefixes:
            if key.startswith(prefix):
                stem = key[len(prefix):]
                if stem not in valid_stems:
                    keys_to_del.append(key)
                break
    for key in keys_to_del:
        del st.session_state[key]

    # 清理 _working_rows / highlighted_box 中已无效的 stem
    for store in ("_working_rows", "highlighted_box"):
        d = st.session_state.get(store, {})
        stale = [k for k in d if k not in valid_stems]
        for k in stale:
            del d[k]



def _get_fallback_class(manual_cls: int, class_options: list[int]) -> int:
    """新框默认类别（labelImg 风格：优先上次手动选择的类别）。"""
    last_cls = st.session_state.get("_last_class")
    if last_cls is not None and last_cls in class_options:
        return last_cls
    return int(manual_cls)


def _load_working_rows(stem: str, labels_dir: Path) -> list[YoloRow]:
    """加载当前图片标注数据（唯一数据源）。

    优先从 _working_rows dict 取；否则从磁盘加载并缓存。
    """
    d = st.session_state._working_rows
    if stem in d:
        return d[stem]
    rows = read_yolo_labels(labels_dir / f"{stem}.txt")
    d[stem] = rows
    return rows


def _auto_save_current(labels_dir: Path, manual_cls: int) -> bool:
    """自动保存当前图片标注（labelImg 风格：切图前保存）。"""
    if not st.session_state.get("auto_save", False):
        return False
    stem = st.session_state.get("_current_stem", "")
    if not stem:
        return False
    rows = st.session_state._working_rows.get(stem)
    if not rows:
        return False
    write_yolo_labels(labels_dir / f"{stem}.txt", rows)
    return True


# ---------------------------------------------------------------------------
# 导航
# ---------------------------------------------------------------------------


def _handle_keyboard_action(
    action: str, paths: list[Path], labels_dir: Path, manual_cls: int
) -> bool:
    """处理键盘快捷键 action。返回 True 表示已处理（需要 rerun）。"""
    n = len(paths)
    if n == 0:
        return False

    if action == "prev":
        _auto_save_current(labels_dir, manual_cls)
        st.session_state.img_index = (st.session_state.img_index - 1) % n
    elif action == "next":
        _auto_save_current(labels_dir, manual_cls)
        st.session_state.img_index = (st.session_state.img_index + 1) % n
    elif action == "mode_rect":
        st.session_state.mode = "新增框（画矩形）"
    elif action == "mode_transform":
        st.session_state.mode = "编辑框（选中/移动/缩放）"
    elif action == "delete_box":
        _delete_last_box()
    elif action.startswith("class_"):
        try:
            cls_num = int(action.split("_")[1])
            st.session_state["_last_class"] = cls_num - 1  # 1-9 → 0-8
        except (ValueError, IndexError):
            pass
    elif action == "save":
        st.session_state.pending_save = True
    else:
        return False

    st.session_state.canvas_tick += 1
    return True


def _delete_last_box() -> None:
    """删除当前图片的最后一个框（用于 Delete 键快捷键）。"""
    stem = st.session_state.get("_current_stem", "")
    if not stem:
        return
    rows = st.session_state._working_rows.get(stem)
    if not rows:
        return
    rows.pop()
    st.session_state._working_rows[stem] = rows


def _delete_box_at_index(stem: str, idx: int) -> None:
    """删除指定索引的框（labelImg 风格：直接操作唯一数据源）。"""
    rows = st.session_state._working_rows.get(stem)
    if rows and 0 <= idx < len(rows):
        rows.pop(idx)
        st.session_state._working_rows[stem] = rows


def _render_navigation(
    paths: list[Path],
    names: list[str],
    labels_dir: Path,
    manual_cls: int,
) -> bool:
    """渲染图片导航栏。返回 True 表示触发了导航（需要 rerun）。

    导航跳转时 stem 自然变化，canvas key 随之更新，无需额外 canvas_tick。
    """
    _apple_card_md("图片导航")

    auto_on = st.session_state.get("auto_save", False)
    col_nav, col_name, col_save = st.columns([1, 3, 1])
    with col_nav:
        prev_label = "◀ 上一张  (A)" + (" 💾" if auto_on else "")
        prev = st.button(prev_label)
    with col_save:
        next_label = "下一张 ▶  (D)" + (" 💾" if auto_on else "")
        next_ = st.button(next_label)

    # prev / next 优先，避免与 selectbox 旧值冲突
    if prev:
        _auto_save_current(labels_dir, manual_cls)
        st.session_state.img_index = (st.session_state.img_index - 1) % len(paths)
        return True
    if next_:
        _auto_save_current(labels_dir, manual_cls)
        st.session_state.img_index = (st.session_state.img_index + 1) % len(paths)
        return True

    # 动态 key：当 img_index 被外部（键盘快捷键等）改变时重建 widget，
    # 避免 widget 返回旧值与新 img_index 冲突导致回退 + 额外 rerun
    sel_ix = st.selectbox(
        "跳转到图片",
        options=list(range(len(names))),
        format_func=lambda i: names[i],
        index=st.session_state.img_index,
        key=f"nav_sel_{st.session_state.img_index}",
    )

    if sel_ix != st.session_state.img_index:
        st.session_state.img_index = sel_ix
        return True

    return False


# ---------------------------------------------------------------------------
# 侧边栏
# ---------------------------------------------------------------------------


def _render_sidebar(
    cfg: dict[str, Any], cfg_path: Path
) -> tuple[Path, Path, str, bool, int, float, list[str], list[int], dict[int, str], int, float]:
    """渲染整个侧边栏，返回所有用户配置值。"""
    _apple_card_md("数据与模型")

    # --- 路径输入 ---
    images_dir_in = st.text_input(
        "图片文件夹路径",
        value=str(cfg.get("images_dir", Path.cwd() / "dataset" / "images")),
        help="只读此文件夹下的 jpg/png 等图片。标签默认写入「与图片文件夹同级的 labels」目录。",
    )
    labels_dir_in = st.text_input(
        "标签保存文件夹（可选）",
        value=str(cfg.get("labels_dir", "")),
        help="留空则使用 <图片文件夹的上一级>/labels",
    )
    images_dir = Path(images_dir_in.strip()).expanduser()
    if labels_dir_in.strip():
        labels_dir = Path(labels_dir_in.strip()).expanduser()
    else:
        labels_dir = images_dir.parent / "labels"

    st.markdown(f"**当前标签目录:** `{labels_dir}`")

    # --- 模型参数 ---
    model_path = st.text_input(
        "YOLO 权重路径", value=str(cfg.get("model_path", "yolov8n.pt"))
    )
    use_coco_boat = st.checkbox(
        "仅保留 COCO「船 boat」（类别 8）",
        value=bool(cfg.get("use_coco_boat", True)),
        help="关闭此项时：使用你提供的自定义权重，并保留模型输出的类别编号。",
    )
    out_cls = st.number_input(
        "写入标签的类别 ID（仅「仅保留 boat」开启时）",
        min_value=0,
        max_value=999,
        value=int(cfg.get("out_cls", 0)),
        step=1,
    )
    conf = st.slider(
        "检测置信度阈值",
        0.05,
        0.95,
        float(cfg.get("conf", 0.25)),
        0.05,
    )

    # --- 类别配置 ---
    _apple_card_md("类别配置")
    class_names_raw = st.text_area(
        "船只类别列表（每行一个，顺序即类别 ID）",
        value=str(cfg.get("class_names_raw", "ship\n")),
        height=120,
        help="每行一个名称，行号 = 类别 ID。例如：\\n0=ship\\n1=cargo\\n2=fishing",
    )
    class_names = [s.strip() for s in class_names_raw.splitlines() if s.strip()]
    if not class_names:
        class_names = ["ship"]
    class_options = list(range(len(class_names)))
    class_labels = {i: f"{i} - {class_names[i]}" for i in class_options}

    manual_cls = st.selectbox(
        "新画框默认类别",
        options=class_options,
        format_func=lambda i: class_labels[i],
        index=0,
    )
    # labelImg: 显示当前实际生效的默认类别（可能被 1-9 快捷键覆盖）
    last_cls = st.session_state.get("_last_class")
    effective_cls = last_cls if last_cls is not None and last_cls in class_options else manual_cls
    st.caption(
        f"当前生效: **{effective_cls} - {class_names[effective_cls]}**"
        f"{' (快捷键)' if last_cls is not None else ''}  |  按 1-9 快速切换"
    )

    auto_save = st.checkbox(
        "切换图片时自动保存",
        value=bool(st.session_state.get("auto_save", False)),
        help="勾选后，按 A/D 切换图片前自动保存当前标注（无需手动 Ctrl+S）。",
    )
    st.session_state["auto_save"] = auto_save

    iou_thresh = st.slider(
        "追加推理 IoU 去重阈值",
        0.1,
        0.95,
        float(cfg.get("iou_thresh", 0.8)),
        0.05,
    )

    # --- 操作按钮 ---
    if st.button("保存设置到 config.json", use_container_width=True):
        _save_config(
            cfg_path,
            {
                "images_dir": str(images_dir),
                "labels_dir": str(labels_dir_in.strip()),
                "model_path": model_path.strip(),
                "use_coco_boat": bool(use_coco_boat),
                "out_cls": int(out_cls),
                "conf": float(conf),
                "class_names_raw": class_names_raw,
                "iou_thresh": float(iou_thresh),
                "img_index": int(st.session_state.img_index),
            },
        )
        st.success("已保存到 config.json")

    if st.button("刷新图片列表", use_container_width=True):
        st.session_state.img_index = 0
        st.session_state.canvas_tick += 1
        st.rerun()

    img_list = _list_images(images_dir)
    st.markdown(f"已发现 **{len(img_list)}** 张图片")

    # --- 标注进度 ---
    st.markdown("### 标注进度")
    progress_data = _calculate_annotation_progress(images_dir, labels_dir)
    pct = progress_data["progress"]
    st.markdown(
        f"""
        <div style="background-color:#f5f5f7;border-radius:12px;padding:16px;
        margin-bottom:16px;box-shadow:0 2px 8px rgba(0,0,0,0.05);">
            <div style="display:flex;justify-content:space-between;
            align-items:center;margin-bottom:12px;">
                <span style="font-weight:500;color:#1d1d1f;">总体进度</span>
                <span style="font-weight:600;color:#0071e3;">{pct:.1f}%</span>
            </div>
            <div style="height:6px;background-color:#e0e0e0;border-radius:3px;
            overflow:hidden;">
                <div style="height:100%;width:{pct}%;background-color:#0071e3;
                border-radius:3px;"></div>
            </div>
            <div style="display:flex;justify-content:space-between;margin-top:12px;
            font-size:14px;color:#6e6e73;">
                <span>已标注: {progress_data['annotated']}</span>
                <span>未标注: {progress_data['unannotated']}</span>
                <span>总计: {progress_data['total']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- 图片列表 ---
    if img_list:
        st.markdown("### 图片列表")
        show_n = st.slider("列表显示数量", 10, 200, min(50, len(img_list)))
        for p in img_list[:show_n]:
            ok = _labels_exist_for_image(labels_dir, p)
            st.write(f"{'✅' if ok else '⬜'} {p.name}")

    # --- 一键全部自动标注 ---
    if st.button("对全部图片自动标注", type="primary", use_container_width=True):
        if not images_dir.is_dir():
            st.error("图片文件夹不存在或无法访问。")
        elif not img_list:
            st.error("该文件夹下没有支持的图片。")
        else:
            from auto_annotate import auto_annotate_folder

            bar = st.progress(0.0, text="准备中…")

            def _cb(cur: int, total: int, name: str) -> None:
                bar.progress(cur / max(total, 1), text=f"{cur}/{total}  {name}")

            try:
                ok, n = auto_annotate_folder(
                    images_dir,
                    labels_dir,
                    model_path=model_path.strip(),
                    use_coco_boat_only=use_coco_boat,
                    output_class_id=int(out_cls),
                    conf=float(conf),
                    progress_cb=_cb,
                )
                bar.progress(1.0, text="完成")
                st.success(f"已处理 {ok}/{n} 张，标签保存在 `{labels_dir}`")
            except Exception as e:
                st.error(f"自动标注失败: {e}")
            st.session_state.canvas_tick += 1
            st.rerun()

    st.divider()

    # --- 统计 / 导出 ---
    _apple_card_md("统计 / 导出")
    counts = _count_classes_in_folder(labels_dir)
    if counts:
        max_id = max(counts.keys())
        data = [counts.get(i, 0) for i in range(max_id + 1)]
        st.bar_chart(data, height=180)
    else:
        st.caption("暂无标签统计（labels 目录下没有 txt 或为空）。")

    export_dir_in = st.text_input(
        "批量导出到目录",
        value=str(cfg.get("export_dir", str(Path.cwd() / "export_out"))),
        help="Streamlit 无法弹系统文件夹选择框，这里用路径输入代替。",
    )
    export_formats = st.multiselect(
        "导出格式",
        options=["YOLO", "XML(PascalVOC)", "JSON"],
        default=["YOLO"],
    )
    if st.button("批量导出", use_container_width=True):
        out_root = Path(export_dir_in.strip()).expanduser()
        yolo_out = out_root / "yolo"
        xml_out = out_root / "xml"
        json_out = out_root / "json"
        yolo_out.mkdir(parents=True, exist_ok=True)
        ok = 0
        for img_p in _list_images(images_dir):
            lp = labels_dir / f"{img_p.stem}.txt"
            rows = read_yolo_labels(lp)
            if "YOLO" in export_formats:
                write_yolo_labels(yolo_out / f"{img_p.stem}.txt", rows)
            if "XML(PascalVOC)" in export_formats:
                _export_pascal_voc_xml(xml_out, img_p, rows, class_names)
            if "JSON" in export_formats:
                _export_simple_json(json_out, img_p, rows, class_names)
            ok += 1
        _save_config(cfg_path, {**cfg, "export_dir": str(out_root)})
        st.success(f"已导出 {ok} 张到 `{out_root}`")

    st.divider()

    # --- 使用说明 ---
    _apple_card_md("使用说明")
    st.markdown(
        """
        <ol style="color:#6e6e73;margin:0;padding-left:20px;">
            <li style="margin-bottom:8px;">填好路径后点「刷新图片列表」。</li>
            <li style="margin-bottom:8px;">可先「对全部图片自动标注」批量推理，再逐张修改。</li>
            <li style="margin-bottom:8px;">
                <b>新增框模式 (W)</b>：拖拽画矩形；
                <b>编辑框模式 (E)</b>：选中框后可移动/缩放。</li>
            <li style="margin-bottom:8px;">右侧为每个框选类别；勾选「我已确认」后保存。</li>
            <li style="margin-bottom:8px;">勾选「自动保存」可在切图时自动写入，免去逐张确认。</li>
            <li style="margin-bottom:8px;">按 <b>1-9</b> 快速切换新框默认类别；<b>Delete</b> 删末框。</li>
            <li>标签格式：<code style="background-color:#e8e8ed;padding:2px 6px;
            border-radius:4px;">class xc yc w h</code>（归一化坐标）。</li>
        </ol>
        """,
        unsafe_allow_html=True,
    )

    return (
        images_dir,
        labels_dir,
        model_path.strip(),
        use_coco_boat,
        int(out_cls),
        float(conf),
        class_names,
        class_options,
        class_labels,
        int(manual_cls),
        float(iou_thresh),
    )


# ---------------------------------------------------------------------------
# 画布主体区域
# ---------------------------------------------------------------------------


def _render_canvas_body(
    cur_path: Path,
    stem: str,
    orig_w: int,
    orig_h: int,
    labels_dir: Path,
    manual_cls: int,
    class_names: list[str],
    class_options: list[int],
    class_labels: dict[int, str],
    model_path: str,
    use_coco_boat: bool,
    out_cls: int,
    conf: float,
    iou_thresh: float,
) -> None:
    """渲染画布、类别选择、审核保存区域。

    架构：_working_rows_{stem} = [(cls,xc,yc,w,h), ...] 是当前图片标注的唯一数据源。
    加载/推理/画布调整/改类/删除/保存 都只操作这一个变量（labelImg 风格）。
    """
    label_path = labels_dir / f"{stem}.txt"

    # --- 加载唯一数据源 ---
    working_rows = _load_working_rows(stem, labels_dir)

    # --- 图片适配 ---
    with Image.open(cur_path) as _im:
        disp, scale, offset_x, offset_y = _fit_to_canvas(
            _im.convert("RGB"), CANVAS_W, CANVAS_H
        )

    # 缓存当前图参数
    st.session_state[f"orig_size_{stem}"] = (orig_w, orig_h)
    st.session_state[f"scale_{stem}"] = scale
    st.session_state[f"offset_{stem}"] = (offset_x, offset_y)
    st.session_state["_current_stem"] = stem

    # --- 图片信息头 ---
    _apple_card_md(
        f"📷 {cur_path.name}",
        "当前图尚无标签文件，可在画布上画框后保存；或先运行侧边栏自动标注。"
        if not label_path.is_file()
        else "",
    )

    # --- 初始 drawing ---
    # 当 canvas_tick 变化（自动推理/删除等主动操作）时重建 initial_drawing；
    # canvas_tick 不变（用户拖拽画布触发 rerun）时复用缓存对象，
    # 确保 JSON 完全相同，画布组件不触发重应用。
    highlighted_idx = st.session_state.highlighted_box.get(stem)
    last_tick = st.session_state.get(f"_last_tick_{stem}", -1)
    current_tick = st.session_state.canvas_tick
    tick_changed = (current_tick != last_tick)
    st.session_state[f"_last_tick_{stem}"] = current_tick

    if tick_changed:
        initial = _build_initial_drawing(
            working_rows, float(CANVAS_W), float(CANVAS_H),
            orig_w=orig_w, orig_h=orig_h, scale=scale,
            offset_x=float(offset_x), offset_y=float(offset_y),
            highlight_index=highlighted_idx,
        )
        st.session_state[f"_cached_initial_{stem}"] = initial
    else:
        initial = st.session_state.get(f"_cached_initial_{stem}")

    c1, c2 = st.columns([4, 1])

    with c1:
        # 操作模式
        mode = st.radio(
            "操作模式  (W / E)",
            options=["新增框（画矩形）", "编辑框（选中/移动/缩放）"],
            horizontal=True,
            index=0 if st.session_state.mode.startswith("新增框") else 1,
        )
        drawing_mode = "rect" if mode.startswith("新增框") else "transform"

        # --- 画布 ---
        canvas_result = st_canvas(
            background_image=disp,
            update_streamlit=True,
            height=CANVAS_H,
            width=CANVAS_W,
            drawing_mode=drawing_mode,
            initial_drawing=initial,
            stroke_color="#dc2626",
            stroke_width=2,
            fill_color="rgba(220,38,38,0.08)",
            key=f"v1_{stem}_{st.session_state.canvas_tick}",
        )

    # --- 解析画布 → 更新 working_rows ---
    raw_json = None
    if canvas_result is not None and hasattr(canvas_result, "json_data"):
        raw_json = canvas_result.json_data
    objs = _parse_canvas_json(raw_json)

    # 画布选中联动
    if objs is not None:
        prev_key = f"_prev_objs_{stem}"
        prev_objs = st.session_state.get(prev_key)
        changed_idx = _detect_changed_box(prev_objs, objs)
        if changed_idx is not None:
            match_map = _match_objs_to_rows(objs, working_rows, float(CANVAS_W), float(CANVAS_H))
            if 0 <= changed_idx < len(match_map):
                row_idx = match_map[changed_idx]
                if row_idx >= 0:
                    st.session_state.highlighted_box[stem] = row_idx
        order_idx = _detect_selected_by_order(prev_objs, objs)
        if order_idx is not None:
            match_map2 = _match_objs_to_rows(objs, working_rows, float(CANVAS_W), float(CANVAS_H))
            if 0 <= order_idx < len(match_map2):
                row_idx2 = match_map2[order_idx]
                if row_idx2 >= 0:
                    st.session_state.highlighted_box[stem] = row_idx2
        st.session_state[prev_key] = objs

    # 用画布回传的几何更新 working_rows；类别沿用已有的（新框用 fallback）
    if objs is not None:
        new_geom = canvas_objects_to_yolo_geom(objs, float(CANVAS_W), float(CANVAS_H))
        if offset_x > 0 or offset_y > 0:
            new_geom = adjust_yolo_for_canvas_offset(
                new_geom, float(CANVAS_W), float(CANVAS_H),
                orig_w, orig_h, scale, float(offset_x), float(offset_y),
            )
        match_map = _match_objs_to_rows(objs, working_rows, float(CANVAS_W), float(CANVAS_H))

        fallback_cls = _get_fallback_class(manual_cls, class_options)
        new_rows: list[YoloRow] = []
        for i, (xc, yc, w, h) in enumerate(new_geom):
            match_idx = match_map[i] if i < len(match_map) else -1
            if match_idx >= 0 and match_idx < len(working_rows):
                cid = working_rows[match_idx][0]
            else:
                cid = fallback_cls
            new_rows.append((cid, xc, yc, w, h))
        working_rows = new_rows

    # 持久化 working_rows
    st.session_state._working_rows[stem] = working_rows

    with c2:
        _apple_card_md("审核与保存")
        # 类别统计（labelImg 风格）
        if working_rows:
            cls_counts: dict[str, int] = {}
            for cls_id, *_ in working_rows:
                name = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
                cls_counts[name] = cls_counts.get(name, 0) + 1
            stats_parts = [f"{name}×{cnt}" for name, cnt in sorted(cls_counts.items())]
            st.caption(f"类别统计: {', '.join(stats_parts)}")

        confirmed = st.checkbox("我已确认本图标注无误", value=False)
        save = st.button(
            "确认并保存  (Ctrl+S)",
            type="primary",
            use_container_width=True,
            disabled=not confirmed,
        )
        if st.button("删除当前图标签文件", use_container_width=True):
            if label_path.is_file():
                label_path.unlink()
            st.session_state._working_rows.pop(stem, None)
            st.session_state.highlighted_box.pop(stem, None)
            st.session_state.canvas_tick += 1
            st.success("已删除")
            st.rerun()

    # --- 类别选择：直接操作 _working_rows（labelImg 风格） ---
    with c2:
        _apple_card_md("为每个框选择类别")
        if not working_rows:
            st.info("当前没有框：在画布上拖拽绘制矩形后，再进行保存。")
        else:
            new_rows: list[YoloRow] = []
            for i, (cls_id, xc, yc, w, h) in enumerate(working_rows):
                box_color = BOX_COLORS[i % len(BOX_COLORS)]
                label_num = i + 1
                hl = (highlighted_idx is not None and highlighted_idx == i)

                col_swatch, col_select, col_locate, col_del = st.columns([0.25, 3.25, 0.7, 0.7])
                with col_swatch:
                    fill = "#f59e0b" if hl else box_color
                    st.markdown(
                        f'<div style="width:18px;height:18px;border-radius:4px;'
                        f'background-color:{fill};margin-top:28px;'
                        f'{"box-shadow:0 0 6px #f59e0b;" if hl else ""}'
                        f'"></div>',
                        unsafe_allow_html=True,
                    )
                with col_select:
                    label = f"{'📍' if hl else ''} 框 #{label_num}"
                    picked = st.selectbox(
                        label,
                        options=class_options,
                        format_func=lambda x: class_labels[x],
                        index=class_options.index(cls_id) if cls_id in class_options else 0,
                        key=f"cls_{stem}_{i}_{st.session_state.canvas_tick}",
                    )
                with col_locate:
                    st.markdown("<br>", unsafe_allow_html=True)
                    if st.button(
                        "📍" if hl else "○",
                        key=f"loc_{stem}_{i}_{st.session_state.canvas_tick}",
                        help=f"{'取消定位' if hl else '定位'}框 #{label_num}",
                        type="primary" if hl else "secondary",
                    ):
                        cur = st.session_state.highlighted_box.get(stem)
                        st.session_state.highlighted_box[stem] = (
                            None if cur == i else i
                        )
                        st.session_state.canvas_tick += 1
                        st.rerun()
                with col_del:
                    st.markdown("<br>", unsafe_allow_html=True)
                    if st.button("✕", key=f"del_{stem}_{i}_{st.session_state.canvas_tick}",
                                 help=f"删除框 #{label_num}"):
                        _delete_box_at_index(stem, i)
                        st.session_state.canvas_tick += 1
                        st.rerun()
                new_rows.append((int(picked), xc, yc, w, h))
            st.session_state._working_rows[stem] = new_rows
            working_rows = new_rows

        # --- 追加自动推理 ---
        st.markdown(
            """
            <div style="background-color:#f5f5f7;border-radius:12px;padding:16px;
            box-shadow:0 2px 8px rgba(0,0,0,0.05);">
                <h3 style="color:#1d1d1f;font-size:18px;font-weight:600;
                margin-bottom:16px;">自动化标注（追加）</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("自动推理当前图（追加到画布）", use_container_width=True):
            try:
                from auto_annotate import predict_image_yolo

                preds = predict_image_yolo(
                    cur_path, model_path=model_path,
                    use_coco_boat_only=use_coco_boat,
                    output_class_id=out_cls, conf=conf,
                )

                existing_geom: list[YoloGeom] = [(r[1], r[2], r[3], r[4]) for r in working_rows]
                kept: list[YoloRow] = []
                for cls_id, xc, yc, w, h in preds:
                    cand: YoloGeom = (float(xc), float(yc), float(w), float(h))
                    before_n = len(existing_geom)
                    _ = dedupe_by_iou(existing_geom, [cand], iou_thresh=float(iou_thresh))
                    if len(existing_geom) > before_n:
                        kid = int(cls_id) if int(cls_id) in class_options else _get_fallback_class(manual_cls, class_options)
                        kept.append((kid, float(xc), float(yc), float(w), float(h)))

                if kept:
                    working_rows.extend(kept)
                    st.session_state._working_rows[stem] = working_rows
                    st.session_state.canvas_tick += 1
                    st.success(
                        f"已追加 {len(kept)} 个框"
                        f"（IoU > {float(iou_thresh):.2f} 的预测已去重跳过）"
                    )
                    st.rerun()
                else:
                    st.info("没有可追加的新框（可能都被 IoU 去重过滤了，或模型未检出）。")
            except Exception as e:
                st.error(f"自动推理失败: {e}\n```\n{traceback.format_exc()}\n```")

    # --- 保存逻辑 ---
    kb_save = st.session_state.pop("pending_save", False)
    if kb_save and not confirmed:
        st.warning("请先勾选「我已确认本图标注无误」再保存。")
        st.session_state.pending_save = False
    triggered_save = save or (kb_save and confirmed)
    if triggered_save:
        write_yolo_labels(label_path, working_rows)
        st.session_state._working_rows.pop(stem, None)
        total = st.session_state.get("_num_images", 1)
        st.session_state.img_index = (st.session_state.img_index + 1) % total
        st.success(f"已保存: `{label_path}` → 自动跳转下一张")
        st.session_state.canvas_tick += 1
        st.rerun()

    # --- 底部提示 ---
    st.markdown(
        """
        <div style="background-color:#f5f5f7;border-radius:12px;padding:16px;
        margin-top:24px;box-shadow:0 2px 8px rgba(0,0,0,0.05);">
            <p style="color:#6e6e73;margin:0;">
            <b>快捷键:</b>&nbsp;
            <kbd style="background:#e8e8ed;padding:1px 6px;border-radius:3px;">A</kbd>/<kbd style="background:#e8e8ed;padding:1px 6px;border-radius:3px;">D</kbd> 切图&nbsp;&nbsp;
            <kbd style="background:#e8e8ed;padding:1px 6px;border-radius:3px;">W</kbd>/<kbd style="background:#e8e8ed;padding:1px 6px;border-radius:3px;">E</kbd> 模式&nbsp;&nbsp;
            <kbd style="background:#e8e8ed;padding:1px 6px;border-radius:3px;">1-9</kbd> 切换默认类别&nbsp;&nbsp;
            <kbd style="background:#e8e8ed;padding:1px 6px;border-radius:3px;">Ctrl+S</kbd> 保存&nbsp;&nbsp;
            <kbd style="background:#e8e8ed;padding:1px 6px;border-radius:3px;">Delete</kbd> 删末框
            </p>
            <p style="color:#6e6e73;margin:8px 0 0 0;">
            提示：修改已存在的框请切到「编辑框」模式；勾选侧边栏「自动保存」可避免切换图片时丢失修改。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    try:
        _main_impl()
    except SystemExit:
        raise
    except BaseException as e:
        # 不拦截 Streamlit 内部使用的控制流异常
        cls_name = type(e).__name__
        if "Rerun" in cls_name or "Stop" in cls_name:
            raise
        st.error(f"```\n{traceback.format_exc()}\n```")


def _main_impl() -> None:
    st.set_page_config(page_title="智能化船只标注平台", layout="wide", page_icon="🚢")

    # ---- 页面标题 ----
    st.markdown(
        """
        <div style="background-color:#f5f5f7;border-radius:12px;padding:24px;
        margin-bottom:24px;box-shadow:0 2px 8px rgba(0,0,0,0.05);">
            <h1 style="color:#1d1d1f;font-size:28px;font-weight:600;margin-bottom:8px;">
            🚢智能化船只标注平台</h1>
            <p style="color:#6e6e73;font-size:16px;margin:0;">
            自动检测与批量写入后，可在画布上拖拽矩形继续修改，保存为与图片同名的 .txt 标签（YOLO 格式）。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- 键盘快捷键注入（主页面 JS + 隐藏 iframe） ----
    _inject_keyboard_shortcuts()

    # ---- 配置 ----
    cfg_path = Path.cwd() / "config.json"
    cfg = _load_config(cfg_path)
    _init_session(cfg)

    # ---- 侧边栏 ----
    with st.sidebar:
        (
            images_dir,
            labels_dir,
            model_path,
            use_coco_boat,
            out_cls,
            conf,
            class_names,
            class_options,
            class_labels,
            manual_cls,
            iou_thresh,
        ) = _render_sidebar(cfg, cfg_path)

    # ---- 校验 ----
    if not images_dir.is_dir():
        st.error("请在左侧填写有效的「图片文件夹路径」。")
        return

    paths = _list_images(images_dir)
    if not paths:
        st.warning("该文件夹内没有 jpg/png 等图片。可将图片放入后点击侧边栏「刷新图片列表」。")
        return

    if st.session_state.img_index >= len(paths):
        st.session_state.img_index = 0

    names = [p.name for p in paths]

    # ---- 键盘快捷键处理 ----
    kb_action = _consume_keyboard_action()
    if kb_action and _handle_keyboard_action(kb_action, paths, labels_dir, manual_cls):
        st.rerun()

    # ---- 导航 ----
    if _render_navigation(paths, names, labels_dir, manual_cls):
        st.rerun()

    # ---- 当前图 ----
    cur_path = paths[st.session_state.img_index]

    # 文件可能在两次 render 之间被外部删除，做保护
    if not cur_path.is_file():
        st.error(f"图片文件不存在或无法访问: `{cur_path}`")
        st.session_state.img_index = 0
        st.rerun()

    try:
        with Image.open(cur_path) as _im:
            _im = _im.convert("RGB")
            orig_w, orig_h = _im.size
    except Exception as e:
        st.error(f"无法打开图片 `{cur_path.name}`: {e}")
        st.session_state.img_index = (st.session_state.img_index + 1) % max(len(paths), 1)
        st.rerun()

    st.session_state["_num_images"] = len(paths)

    # 清理已不在当前文件夹中的旧 stem 缓存
    _cleanup_stale_session_keys({p.stem for p in paths})

    _render_canvas_body(
        cur_path=cur_path,
        stem=cur_path.stem,
        orig_w=orig_w,
        orig_h=orig_h,
        labels_dir=labels_dir,
        manual_cls=manual_cls,
        class_names=class_names,
        class_options=class_options,
        class_labels=class_labels,
        model_path=model_path,
        use_coco_boat=use_coco_boat,
        out_cls=out_cls,
        conf=conf,
        iou_thresh=iou_thresh,
    )


if __name__ == "__main__":
    main()
