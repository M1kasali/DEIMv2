"""
DEIMv2 + SAM3 quick test script (single class).

Goal:
- Keep detector visualization (boxes + scores)
- Feed detector boxes to SAM3 (box prompt)
- Overlay SAM3 segmentation mask on output image

Compared with torch_inf_algae_ratio2_singlecls.py:
- Removed color-threshold algae segmentation
- Removed video path and related optimization logic
- Removed CSV/JSON ratio export logic
- Kept a lightweight duplicate-box removal option
"""

import os
import sys
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
from transformers import Sam3TrackerModel, Sam3TrackerProcessor

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from engine.core import YAMLConfig


CLASS_NAMES = ["algae"]


def get_image_files(directory: str) -> List[str]:
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    out = []
    for name in os.listdir(directory):
        ext = os.path.splitext(name)[1].lower()
        if ext in image_extensions:
            out.append(os.path.join(directory, name))
    return sorted(out)


def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def compute_iou(box1, box2) -> float:
    if not isinstance(box1, torch.Tensor):
        box1 = torch.tensor(box1)
    if not isinstance(box2, torch.Tensor):
        box2 = torch.tensor(box2)

    x1 = torch.max(box1[0], box2[0])
    y1 = torch.max(box1[1], box2[1])
    x2 = torch.min(box1[2], box2[2])
    y2 = torch.min(box1[3], box2[3])

    inter_area = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter_area
    return (inter_area / union).item() if union > 0 else 0.0


def compute_containment(outer_box, inner_box) -> float:
    """
    inner_box 有多少比例面积被 outer_box 包含.
    返回值范围 [0, 1].
    """
    if not isinstance(outer_box, torch.Tensor):
        outer_box = torch.tensor(outer_box)
    if not isinstance(inner_box, torch.Tensor):
        inner_box = torch.tensor(inner_box)

    x1 = torch.max(outer_box[0], inner_box[0])
    y1 = torch.max(outer_box[1], inner_box[1])
    x2 = torch.min(outer_box[2], inner_box[2])
    y2 = torch.min(outer_box[3], inner_box[3])

    inter_area = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    inner_area = (inner_box[2] - inner_box[0]) * (inner_box[3] - inner_box[1])
    return (inter_area / inner_area).item() if inner_area > 0 else 0.0


def remove_container_boxes_prefer_small(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    contain_threshold: float = 0.9,
    min_small_boxes: int = 2,
    small_area_ratio_max: float = 0.6,
    same_class_only: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    删除“包住足够多小框”的大框，保留小框.
    判定条件（以某个大框 i 为 outer）:
    - 存在至少 min_small_boxes 个更小框 j
    - area(j)/area(i) <= small_area_ratio_max
    - j 被 i 包含比例 >= contain_threshold
    """
    n = len(boxes)
    if n == 0:
        return boxes, scores, labels

    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = torch.ones(n, dtype=torch.bool)

    for i in range(n):
        if not keep[i]:
            continue

        area_i = float(areas[i].item())
        if area_i <= 0:
            keep[i] = False
            continue

        contained_cnt = 0
        for j in range(n):
            if i == j or not keep[j]:
                continue
            if same_class_only and labels[i] != labels[j]:
                continue

            area_j = float(areas[j].item())
            if area_j <= 0 or area_j >= area_i:
                continue

            if (area_j / area_i) > small_area_ratio_max:
                continue

            contain = compute_containment(boxes[i], boxes[j])
            if contain >= contain_threshold:
                contained_cnt += 1

            if contained_cnt >= min_small_boxes:
                keep[i] = False
                break

    return boxes[keep], scores[keep], labels[keep]


def remove_duplicate_boxes(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(boxes) == 0:
        return boxes, scores, labels

    order = torch.argsort(scores, descending=True)
    boxes = boxes[order]
    scores = scores[order]
    labels = labels[order]

    keep = torch.ones(len(boxes), dtype=torch.bool)
    for i in range(len(boxes)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(boxes)):
            if not keep[j]:
                continue
            if labels[i] != labels[j]:
                continue
            if compute_iou(boxes[i], boxes[j]) > iou_threshold:
                keep[j] = False

    return boxes[keep], scores[keep], labels[keep]


def clip_box_xyxy(box: torch.Tensor, width: int, height: int) -> Optional[List[int]]:
    x1, y1, x2, y2 = [int(v) for v in box.tolist()]
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def pick_best_mask(masks_obj: torch.Tensor, iou_scores_obj: Optional[torch.Tensor]) -> np.ndarray:
    # masks_obj: [M, H, W] or [H, W]
    if masks_obj.ndim == 2:
        best = masks_obj
    else:
        idx = 0
        if iou_scores_obj is not None and iou_scores_obj.numel() == masks_obj.shape[0]:
            idx = int(torch.argmax(iou_scores_obj).item())
        best = masks_obj[idx]
    return best.detach().cpu().numpy()


def pick_mask_with_fill_control(
    masks_obj: torch.Tensor,
    iou_scores_obj: Optional[torch.Tensor],
    box_xyxy: List[int],
    max_fill_ratio: float = 0.9,
) -> np.ndarray:
    """
    从多候选 mask 中选择更稳妥的一张：
    - 优先选框内填充比例 <= max_fill_ratio 的候选里 iou 分数最高者
    - 若都过大，则退化为选“框内填充比例最小”的候选
    """
    x1, y1, x2, y2 = box_xyxy
    box_area = max(1, (x2 - x1) * (y2 - y1))

    if masks_obj.ndim == 2:
        return masks_obj.detach().cpu().numpy()

    if masks_obj.ndim != 3:
        # 异常维度时，回退到旧逻辑
        return pick_best_mask(masks_obj, iou_scores_obj)

    n = masks_obj.shape[0]
    candidate_scores = []
    candidate_fills = []
    candidate_masks = []

    in_box = None
    for idx in range(n):
        m = masks_obj[idx].detach().cpu().numpy().astype(bool)
        if in_box is None:
            in_box = np.zeros_like(m, dtype=bool)
            in_box[y1:y2, x1:x2] = True
        fill_ratio = float((m & in_box).sum() / box_area)
        candidate_masks.append(m)
        candidate_fills.append(fill_ratio)

        if iou_scores_obj is not None and idx < iou_scores_obj.numel():
            candidate_scores.append(float(iou_scores_obj[idx].item()))
        else:
            candidate_scores.append(0.0)

    valid = [i for i, fr in enumerate(candidate_fills) if fr <= max_fill_ratio]
    if valid:
        best_idx = max(valid, key=lambda i: candidate_scores[i])
    else:
        best_idx = int(np.argmin(np.asarray(candidate_fills)))

    return candidate_masks[best_idx]


def segment_with_sam3(
    image_bgr: np.ndarray,
    image_pil: Image.Image,
    boxes_xyxy: List[List[int]],
    sam_model: Sam3TrackerModel,
    sam_processor: Sam3TrackerProcessor,
    mask_threshold: float = 0.0,
    max_fill_ratio: float = 0.9,
    refine_hsv_in_box: bool = False,
    refine_h_lower: int = 25,
    refine_h_upper: int = 95,
    refine_s_thresh: int = 45,
    refine_v_thresh: int = 35,
) -> np.ndarray:
    image_w, image_h = image_pil.size
    union_mask = np.zeros((image_h, image_w), dtype=bool)

    for box in boxes_xyxy:
        x1, y1, x2, y2 = box
        inputs = sam_processor(images=image_pil, input_boxes=[[[x1, y1, x2, y2]]], return_tensors="pt")
        inputs = {k: (v.to(sam_model.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = sam_model(**inputs, multimask_output=True)

        original_sizes = inputs["original_sizes"].detach().cpu()
        masks = sam_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            original_sizes,
            mask_threshold=mask_threshold,
            binarize=True,
        )[0]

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

        mask = pick_mask_with_fill_control(
            masks_obj=masks_obj,
            iou_scores_obj=iou_scores_obj,
            box_xyxy=box,
            max_fill_ratio=max_fill_ratio,
        ).astype(bool)

        if refine_hsv_in_box:
            roi = image_bgr[y1:y2, x1:x2]
            if roi.size > 0:
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                h = hsv[:, :, 0]
                s = hsv[:, :, 1]
                v = hsv[:, :, 2]
                color_mask = (
                    (h >= refine_h_lower)
                    & (h <= refine_h_upper)
                    & (s >= refine_s_thresh)
                    & (v >= refine_v_thresh)
                )
                mask_roi = mask[y1:y2, x1:x2]
                mask[y1:y2, x1:x2] = (mask_roi & color_mask)

        # Restrict to detector box to avoid mask spillover.
        in_box = np.zeros_like(mask, dtype=bool)
        in_box[y1:y2, x1:x2] = True
        union_mask |= (mask & in_box)

    return union_mask


def overlay_and_draw(
    image_bgr: np.ndarray,
    boxes_xyxy: List[List[int]],
    labels: torch.Tensor,
    scores: torch.Tensor,
    union_mask: np.ndarray,
    mask_alpha: float = 0.45,
    mask_mode: str = "contour",
    summary_position: str = "right",
) -> np.ndarray:
    vis = image_bgr.copy()
    h, w = vis.shape[:2]

    scale = max(1.0, max(h, w) / 1280.0)
    font_scale_box = 0.8 * scale
    font_scale_sum = 0.9 * scale
    thickness_text = max(2, int(round(2 * scale)))
    thickness_rect = max(2, int(round(3 * scale)))
    pad = max(4, int(round(8 * scale)))
    margin = max(10, int(round(20 * scale)))

    if mask_mode == "fill":
        color_mask = np.zeros_like(vis, dtype=np.uint8)
        color_mask[union_mask] = (255, 255, 0)
        vis = cv2.addWeighted(vis, 1.0, color_mask, mask_alpha, 0.0)
    elif mask_mode == "contour":
        mask_u8 = (union_mask.astype(np.uint8) * 255)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 255), thickness_rect)

    for i, box in enumerate(boxes_xyxy):
        x1, y1, x2, y2 = box
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), thickness_rect)
        class_id = int(labels[i].item())
        class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"class_{class_id}"
        text = f"{class_name} {float(scores[i].item()):.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale_box, thickness_text)
        y0 = max(0, y1 - th - pad)
        cv2.rectangle(vis, (x1, y0), (x1 + tw + pad, y1), (0, 0, 255), -1)
        cv2.putText(vis, text, (x1 + pad // 2, y1 - pad // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale_box, (255, 255, 255), thickness_text, cv2.LINE_AA)

    algae_pixels = int(union_mask.sum())
    ratio = algae_pixels / float(h * w) if h > 0 and w > 0 else 0.0
    summary = f"SAM3 Algae Ratio: {ratio * 100:.2f}%"
    (tw, th), _ = cv2.getTextSize(summary, cv2.FONT_HERSHEY_SIMPLEX, font_scale_sum, thickness_text)
    x = w - tw - margin if summary_position == "right" else margin // 2 + pad // 2
    y = margin + th
    cv2.rectangle(vis, (x - pad, margin // 2), (x + tw + pad, y + pad), (0, 0, 255), -1)
    cv2.putText(vis, summary, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale_sum,
                (255, 255, 255), thickness_text, cv2.LINE_AA)
    return vis


def load_detector(args):
    cfg = YAMLConfig(args.config, resume=args.resume)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    checkpoint = torch.load(args.resume, map_location="cpu")
    state = checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]
    cfg.model.load_state_dict(state)

    class Detector(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)
            return outputs

    det_device = resolve_device(args.device)
    model = Detector().to(det_device).eval()
    return model, det_device, cfg.yaml_cfg["eval_spatial_size"]


def process_one_image(
    file_path: str,
    detector: nn.Module,
    det_device: str,
    sam_model: Sam3TrackerModel,
    sam_processor: Sam3TrackerProcessor,
    img_size=(640, 640),
    conf_threshold: float = 0.35,
    remove_container_boxes: bool = False,
    container_min_small_boxes: int = 2,
    container_contain_threshold: float = 0.9,
    container_small_area_ratio_max: float = 0.6,
    container_same_class_only: bool = True,
    remove_duplicates: bool = False,
    iou_threshold: float = 0.5,
    mask_threshold: float = 0.0,
    sam_max_fill_ratio: float = 0.9,
    refine_hsv_in_box: bool = False,
    refine_h_lower: int = 25,
    refine_h_upper: int = 95,
    refine_s_thresh: int = 45,
    refine_v_thresh: int = 35,
    mask_alpha: float = 0.45,
    mask_mode: str = "contour",
    summary_position: str = "right",
) -> Tuple[np.ndarray, np.ndarray]:
    image_bgr = cv2.imread(file_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {file_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(image_rgb)
    w, h = image_pil.size

    transforms = T.Compose([T.Resize(img_size), T.ToTensor()])
    im_data = transforms(image_pil).unsqueeze(0).to(det_device)
    orig_size = torch.tensor([[w, h]], device=det_device)

    with torch.no_grad():
        labels, boxes, scores = detector(im_data, orig_size)

    scores_i = scores[0]
    keep = scores_i > conf_threshold
    labels_i = labels[0][keep]
    boxes_i = boxes[0][keep]
    scores_i = scores_i[keep]

    if remove_container_boxes and len(boxes_i) > 0:
        boxes_i, scores_i, labels_i = remove_container_boxes_prefer_small(
            boxes=boxes_i,
            scores=scores_i,
            labels=labels_i,
            contain_threshold=container_contain_threshold,
            min_small_boxes=container_min_small_boxes,
            small_area_ratio_max=container_small_area_ratio_max,
            same_class_only=container_same_class_only,
        )

    if remove_duplicates and len(boxes_i) > 0:
        boxes_i, scores_i, labels_i = remove_duplicate_boxes(boxes_i, scores_i, labels_i, iou_threshold=iou_threshold)

    boxes_xyxy = []
    keep_idx = []
    for idx, b in enumerate(boxes_i):
        c = clip_box_xyxy(b, w, h)
        if c is not None:
            boxes_xyxy.append(c)
            keep_idx.append(idx)

    if keep_idx:
        idx_tensor = torch.tensor(keep_idx, dtype=torch.long, device=labels_i.device)
        labels_i = labels_i[idx_tensor]
        scores_i = scores_i[idx_tensor]
    else:
        labels_i = labels_i[:0]
        scores_i = scores_i[:0]

    if boxes_xyxy:
        union_mask = segment_with_sam3(
            image_bgr=image_bgr,
            image_pil=image_pil,
            boxes_xyxy=boxes_xyxy,
            sam_model=sam_model,
            sam_processor=sam_processor,
            mask_threshold=mask_threshold,
            max_fill_ratio=sam_max_fill_ratio,
            refine_hsv_in_box=refine_hsv_in_box,
            refine_h_lower=refine_h_lower,
            refine_h_upper=refine_h_upper,
            refine_s_thresh=refine_s_thresh,
            refine_v_thresh=refine_v_thresh,
        )
    else:
        union_mask = np.zeros((h, w), dtype=bool)

    vis = overlay_and_draw(
        image_bgr=image_bgr,
        boxes_xyxy=boxes_xyxy,
        labels=labels_i,
        scores=scores_i,
        union_mask=union_mask,
        mask_alpha=mask_alpha,
        mask_mode=mask_mode,
        summary_position=summary_position,
    )
    return vis, union_mask


def main(args):
    detector, det_device, img_size = load_detector(args)
    sam_device = resolve_device(args.sam_device)

    print(f"[INFO] Detector device: {det_device}")
    print(f"[INFO] SAM3 device: {sam_device}")
    print(f"[INFO] Loading SAM3 from: {args.sam_model_dir}")
    sam_model = Sam3TrackerModel.from_pretrained(args.sam_model_dir).to(sam_device).eval()
    sam_processor = Sam3TrackerProcessor.from_pretrained(args.sam_model_dir)

    os.makedirs(args.output, exist_ok=True)

    if os.path.isdir(args.input):
        file_paths = get_image_files(args.input)
    elif os.path.isfile(args.input):
        ext = os.path.splitext(args.input)[1].lower()
        if ext not in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}:
            raise ValueError("This quick SAM3 test script currently supports images only.")
        file_paths = [args.input]
    else:
        raise FileNotFoundError(f"Invalid input path: {args.input}")

    if not file_paths:
        raise ValueError("No image files found.")

    print(f"[INFO] Found {len(file_paths)} image(s).")

    for file_path in tqdm(file_paths, desc="Processing", unit="img"):
        vis, union_mask = process_one_image(
            file_path=file_path,
            detector=detector,
            det_device=det_device,
            sam_model=sam_model,
            sam_processor=sam_processor,
            img_size=img_size,
            conf_threshold=args.conf_threshold,
            remove_container_boxes=args.remove_container_boxes,
            container_min_small_boxes=args.container_min_small_boxes,
            container_contain_threshold=args.container_contain_threshold,
            container_small_area_ratio_max=args.container_small_area_ratio_max,
            container_same_class_only=(not args.container_cross_class),
            remove_duplicates=args.remove_duplicates,
            iou_threshold=args.iou_threshold,
            mask_threshold=args.mask_threshold,
            sam_max_fill_ratio=args.sam_max_fill_ratio,
            refine_hsv_in_box=args.refine_hsv_in_box,
            refine_h_lower=args.refine_h_lower,
            refine_h_upper=args.refine_h_upper,
            refine_s_thresh=args.refine_s_thresh,
            refine_v_thresh=args.refine_v_thresh,
            mask_alpha=args.mask_alpha,
            mask_mode=args.mask_mode,
            summary_position=args.summary_position,
        )

        name, ext = os.path.splitext(os.path.basename(file_path))
        out_vis = os.path.join(args.output, f"{name}_sam3_result{ext}")
        cv2.imwrite(out_vis, vis)

        if args.save_mask_png:
            out_mask = os.path.join(args.output, f"{name}_sam3_mask.png")
            cv2.imwrite(out_mask, union_mask.astype(np.uint8) * 255)

    print(f"[OK] Done. Results saved in: {args.output}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DEIMv2 detection + SAM3 mask overlay (single class)")
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to detection config")
    parser.add_argument("-r", "--resume", type=str, required=True, help="Path to detection checkpoint")
    parser.add_argument("-i", "--input", type=str, required=True, help="Image file or image directory")
    parser.add_argument("-o", "--output", type=str, default="result_algae_sam3", help="Output directory")

    parser.add_argument("--device", type=str, default="cuda:0", help="Detector device: cuda:0/cpu/auto")
    parser.add_argument("--sam_device", type=str, default="auto", help="SAM3 device: cuda:0/cpu/auto")
    parser.add_argument("--sam_model_dir", type=str, default="/home/zjl/lxy/sam3", help="Local SAM3 model dir")

    parser.add_argument("--conf_threshold", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--remove_container_boxes", action="store_true",
                        help="Drop large boxes that contain enough smaller boxes")
    parser.add_argument("--container_min_small_boxes", type=int, default=2,
                        help="Min number of smaller contained boxes required to drop a large box")
    parser.add_argument("--container_contain_threshold", type=float, default=0.9,
                        help="Containment threshold for each small box (0-1)")
    parser.add_argument("--container_small_area_ratio_max", type=float, default=0.6,
                        help="Only treat a box as 'small' when small_area/large_area <= this value")
    parser.add_argument("--container_cross_class", action="store_true",
                        help="Allow container-box pruning across classes")
    parser.add_argument("--remove_duplicates", action="store_true", help="Enable simple duplicate removal")
    parser.add_argument("--iou_threshold", type=float, default=0.5, help="IoU threshold for duplicate removal")

    parser.add_argument("--mask_threshold", type=float, default=0.15,
                        help="SAM mask binarization threshold in post_process_masks")
    parser.add_argument("--sam_max_fill_ratio", type=float, default=0.9,
                        help="If all SAM candidates over-fill a box, choose the smallest-fill candidate")
    parser.add_argument("--refine_hsv_in_box", action="store_true",
                        help="Refine SAM mask by HSV constraints inside each detection box")
    parser.add_argument("--refine_h_lower", type=int, default=25, help="HSV refine: H lower")
    parser.add_argument("--refine_h_upper", type=int, default=95, help="HSV refine: H upper")
    parser.add_argument("--refine_s_thresh", type=int, default=45, help="HSV refine: S threshold")
    parser.add_argument("--refine_v_thresh", type=int, default=35, help="HSV refine: V threshold")
    parser.add_argument("--mask_alpha", type=float, default=0.15, help="Mask fill alpha (used when --mask_mode fill)")
    parser.add_argument("--mask_mode", choices=["fill", "contour", "none"], default="contour",
                        help="Mask visualization mode")
    parser.add_argument("--summary_position", choices=["left", "right"], default="right", help="Summary text position")
    parser.add_argument("--save_mask_png", action="store_true", help="Also save binary mask png")

    args = parser.parse_args()
    main(args)
