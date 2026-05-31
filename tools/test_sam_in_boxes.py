#!/usr/bin/env python3
"""
在已有检测框内测试 SAM3 分割效果。

支持三种框输入方式：
1) --boxes "x1,y1,x2,y2,score;x1,y1,x2,y2"
2) --boxes-json /path/to/boxes.json
3) --yolo-txt /path/to/labels.txt

输出：
- 可视化图（框 + SAM mask + 占比）
- 全图二值 mask
- 每个框的统计 JSON
"""

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam3TrackerModel, Sam3TrackerProcessor


def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def clip_box_xyxy(box: List[float], width: int, height: int) -> Optional[List[int]]:
    x1, y1, x2, y2 = box
    x1 = int(max(0, min(round(x1), width - 1)))
    y1 = int(max(0, min(round(y1), height - 1)))
    x2 = int(max(0, min(round(x2), width)))
    y2 = int(max(0, min(round(y2), height)))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def xywh_to_xyxy(x: float, y: float, w: float, h: float) -> List[float]:
    return [x, y, x + w, y + h]


def parse_boxes_str(boxes_str: str) -> List[Dict]:
    out = []
    for seg in boxes_str.split(";"):
        seg = seg.strip()
        if not seg:
            continue
        vals = [float(v.strip()) for v in seg.split(",") if v.strip()]
        if len(vals) < 4:
            continue
        box = vals[:4]
        score = vals[4] if len(vals) >= 5 else None
        out.append({"bbox": box, "score": score, "source": "cli_string"})
    return out


def load_boxes_json(json_path: str, bbox_format: str) -> List[Dict]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        if "detections" in data:
            data = data["detections"]
        elif "boxes" in data:
            boxes = data["boxes"]
            scores = data.get("scores", [])
            rows = []
            for i, b in enumerate(boxes):
                sc = scores[i] if i < len(scores) else None
                rows.append({"bbox": b, "score": sc})
            data = rows
        else:
            raise ValueError("JSON 字典中未找到 detections 或 boxes 字段。")

    if not isinstance(data, list):
        raise ValueError("boxes-json 必须是 list 或带 detections/boxes 的 dict。")

    out = []
    for item in data:
        score = None
        if isinstance(item, dict):
            if "score" in item:
                score = float(item["score"])
            if "bbox" in item:
                box = [float(v) for v in item["bbox"][:4]]
            elif "box" in item:
                box = [float(v) for v in item["box"][:4]]
            elif "xyxy" in item:
                box = [float(v) for v in item["xyxy"][:4]]
            elif "xywh" in item:
                box = xywh_to_xyxy(*[float(v) for v in item["xywh"][:4]])
            else:
                continue
        elif isinstance(item, (list, tuple)) and len(item) >= 4:
            box = [float(v) for v in item[:4]]
            if len(item) >= 5:
                score = float(item[4])
        else:
            continue

        if bbox_format == "xywh":
            box = xywh_to_xyxy(*box)
        out.append({"bbox": box, "score": score, "source": "json"})
    return out


def load_yolo_txt(txt_path: str, width: int, height: int) -> List[Dict]:
    out = []
    with open(txt_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]

    for ln in lines:
        parts = ln.split()
        if len(parts) < 5:
            continue
        vals = [float(x) for x in parts]
        # YOLO 标准: cls cx cy w h (归一化)
        cx, cy, bw, bh = vals[1], vals[2], vals[3], vals[4]
        score = vals[5] if len(vals) >= 6 else None

        # 兼容像素坐标（若 >1 认为非归一化）
        if max(abs(cx), abs(cy), abs(bw), abs(bh)) <= 1.5:
            x1 = (cx - bw / 2.0) * width
            y1 = (cy - bh / 2.0) * height
            x2 = (cx + bw / 2.0) * width
            y2 = (cy + bh / 2.0) * height
        else:
            x1 = cx - bw / 2.0
            y1 = cy - bh / 2.0
            x2 = cx + bw / 2.0
            y2 = cy + bh / 2.0

        out.append({"bbox": [x1, y1, x2, y2], "score": score, "source": "yolo_txt"})
    return out


def prepare_boxes(
    image_w: int,
    image_h: int,
    boxes_str: Optional[str],
    boxes_json: Optional[str],
    yolo_txt: Optional[str],
    bbox_format: str,
) -> List[Dict]:
    raw: List[Dict] = []
    if boxes_str:
        raw.extend(parse_boxes_str(boxes_str))
    if boxes_json:
        raw.extend(load_boxes_json(boxes_json, bbox_format=bbox_format))
    if yolo_txt:
        raw.extend(load_yolo_txt(yolo_txt, width=image_w, height=image_h))

    clipped = []
    for i, obj in enumerate(raw):
        c = clip_box_xyxy(obj["bbox"], image_w, image_h)
        if c is None:
            continue
        clipped.append(
            {
                "id": i,
                "bbox": c,
                "score": obj.get("score"),
                "source": obj.get("source", "unknown"),
            }
        )
    return clipped


def pick_best_mask(masks_obj: torch.Tensor, iou_scores_obj: Optional[torch.Tensor]) -> np.ndarray:
    # masks_obj: [M, H, W] or [H, W]
    if masks_obj.ndim == 2:
        best = masks_obj
    else:
        if iou_scores_obj is not None:
            # iou_scores_obj: [M]
            idx = int(torch.argmax(iou_scores_obj).item())
        else:
            idx = 0
        best = masks_obj[idx]
    return best.detach().cpu().numpy().astype(bool)


def segment_boxes_with_sam(
    image_pil: Image.Image,
    boxes: List[Dict],
    model: Sam3TrackerModel,
    processor: Sam3TrackerProcessor,
    mask_threshold: float = 0.0,
) -> Tuple[np.ndarray, List[Dict]]:
    image_w, image_h = image_pil.size
    union_mask = np.zeros((image_h, image_w), dtype=bool)
    stats = []

    for box_obj in boxes:
        x1, y1, x2, y2 = box_obj["bbox"]
        input_boxes = [[[x1, y1, x2, y2]]]

        inputs = processor(
            images=image_pil,
            input_boxes=input_boxes,
            return_tensors="pt",
        )
        inputs = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        masks = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
        # 兼容输出维度:
        # [obj, multimask, H, W] / [multimask, H, W] / [H, W]
        if masks.ndim == 4:
            masks_obj = masks[0]
        else:
            masks_obj = masks

        iou_scores_obj = None
        if hasattr(outputs, "iou_scores") and outputs.iou_scores is not None:
            iou_scores = outputs.iou_scores.detach().cpu()
            if iou_scores.ndim == 3:
                iou_scores_obj = iou_scores[0, 0]
            elif iou_scores.ndim == 2:
                iou_scores_obj = iou_scores[0]
            elif iou_scores.ndim == 1:
                iou_scores_obj = iou_scores

        mask_bool = pick_best_mask(masks_obj, iou_scores_obj)

        # 只统计框内像素，避免 mask 外溢影响结果
        box_mask = np.zeros_like(mask_bool, dtype=bool)
        box_mask[y1:y2, x1:x2] = True
        if mask_threshold > 0 and mask_bool.dtype != np.bool_:
            mask_bool = mask_bool > mask_threshold
        mask_in_box = mask_bool & box_mask
        union_mask |= mask_in_box

        algae_pixels_box = int(mask_in_box[y1:y2, x1:x2].sum())
        box_area = int((x2 - x1) * (y2 - y1))
        stats.append(
            {
                "box_id": int(box_obj["id"]),
                "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                "score": None if box_obj["score"] is None else float(box_obj["score"]),
                "box_area_pixels": box_area,
                "algae_pixels_in_box": algae_pixels_box,
                "algae_ratio_in_box": float(algae_pixels_box / box_area) if box_area > 0 else 0.0,
            }
        )

    return union_mask, stats


def draw_result(
    image_bgr: np.ndarray,
    boxes: List[Dict],
    union_mask: np.ndarray,
    ratio_all: float,
    ratio_in_boxes: float,
) -> np.ndarray:
    vis = image_bgr.copy()
    mask_color = np.zeros_like(vis, dtype=np.uint8)
    mask_color[union_mask] = (255, 255, 0)
    vis = cv2.addWeighted(vis, 1.0, mask_color, 0.45, 0.0)

    for b in boxes:
        x1, y1, x2, y2 = b["bbox"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
        text = "algae"
        if b["score"] is not None:
            text += f" {float(b['score']):.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        y0 = max(0, y1 - th - 8)
        cv2.rectangle(vis, (x1, y0), (x1 + tw + 8, y1), (0, 0, 255), -1)
        cv2.putText(vis, text, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    summary = f"SAM Algae Ratio(all): {ratio_all * 100:.2f}% | in_boxes: {ratio_in_boxes * 100:.2f}%"
    (tw, th), _ = cv2.getTextSize(summary, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    x = max(10, vis.shape[1] - tw - 20)
    y = 10 + th + 10
    cv2.rectangle(vis, (x - 8, 10), (x + tw + 8, y + 8), (0, 0, 255), -1)
    cv2.putText(vis, summary, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def main():
    parser = argparse.ArgumentParser(description="测试 SAM3 在检测框内分割蓝藻")
    parser.add_argument("--image", type=str, required=True, help="输入图片路径")
    parser.add_argument("--model-dir", type=str, default="/home/zjl/lxy/sam3", help="SAM3 本地模型目录")
    parser.add_argument("--device", type=str, default="auto", help="auto/cpu/cuda:0")
    parser.add_argument("--out-dir", type=str, default="sam_box_test_result", help="输出目录")
    parser.add_argument("--boxes", type=str, default=None, help='框字符串: "x1,y1,x2,y2,score;x1,y1,x2,y2"')
    parser.add_argument("--boxes-json", type=str, default=None, help="检测框 JSON 路径")
    parser.add_argument("--yolo-txt", type=str, default=None, help="YOLO 标签路径")
    parser.add_argument("--bbox-format", type=str, default="xyxy", choices=["xyxy", "xywh"], help="boxes-json 默认坐标格式")
    args = parser.parse_args()

    if not any([args.boxes, args.boxes_json, args.yolo_txt]):
        raise ValueError("请至少提供一种框输入: --boxes / --boxes-json / --yolo-txt")

    os.makedirs(args.out_dir, exist_ok=True)

    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        raise FileNotFoundError(f"无法读取图片: {args.image}")
    image_h, image_w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(image_rgb)

    boxes = prepare_boxes(
        image_w=image_w,
        image_h=image_h,
        boxes_str=args.boxes,
        boxes_json=args.boxes_json,
        yolo_txt=args.yolo_txt,
        bbox_format=args.bbox_format,
    )
    if not boxes:
        raise ValueError("可用检测框数量为 0，请检查输入框格式或坐标范围。")

    device = resolve_device(args.device)
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Loading SAM3 from: {args.model_dir}")
    model = Sam3TrackerModel.from_pretrained(args.model_dir).to(device).eval()
    processor = Sam3TrackerProcessor.from_pretrained(args.model_dir)

    union_mask, per_box_stats = segment_boxes_with_sam(image_pil, boxes, model, processor)

    # 指标
    total_pixels = float(image_h * image_w)
    union_boxes_mask = np.zeros((image_h, image_w), dtype=bool)
    for b in boxes:
        x1, y1, x2, y2 = b["bbox"]
        union_boxes_mask[y1:y2, x1:x2] = True
    box_union_area = int(union_boxes_mask.sum())

    algae_pixels_all = int(union_mask.sum())
    ratio_all = algae_pixels_all / total_pixels if total_pixels > 0 else 0.0
    ratio_in_boxes = algae_pixels_all / float(box_union_area) if box_union_area > 0 else 0.0

    # 可视化与保存
    vis = draw_result(image_bgr, boxes, union_mask, ratio_all=ratio_all, ratio_in_boxes=ratio_in_boxes)
    stem = os.path.splitext(os.path.basename(args.image))[0]
    vis_path = os.path.join(args.out_dir, f"{stem}_sam_vis.jpg")
    mask_path = os.path.join(args.out_dir, f"{stem}_sam_mask.png")
    json_path = os.path.join(args.out_dir, f"{stem}_sam_stats.json")

    cv2.imwrite(vis_path, vis)
    cv2.imwrite(mask_path, (union_mask.astype(np.uint8) * 255))

    result = {
        "image": os.path.abspath(args.image),
        "model_dir": os.path.abspath(args.model_dir),
        "device": device,
        "box_count": len(boxes),
        "algae_pixels_union": algae_pixels_all,
        "algae_ratio_all_image": ratio_all,
        "algae_ratio_in_box_union": ratio_in_boxes,
        "boxes": per_box_stats,
        "outputs": {
            "visualization": os.path.abspath(vis_path),
            "mask": os.path.abspath(mask_path),
        },
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"[OK] 结果图:   {vis_path}")
    print(f"[OK] 掩码图:   {mask_path}")
    print(f"[OK] 统计JSON: {json_path}")


if __name__ == "__main__":
    main()
