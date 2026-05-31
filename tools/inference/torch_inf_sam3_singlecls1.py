"""
DEIMv2 + SAM3 quick test script (single class) — v2

主要改动（相对 v1）：
1. 颜色后处理从 HSV 改为 ExG = 2G - R - B：
   - 蓝藻（绿/黄绿）→ 显著为正
   - 清水、灰白反光 → 接近 0 或为负
   - 比 HSV 在水面反光场景下更鲁棒
   保留 --refine_hsv_in_box 入口以兼容旧调用；新增 --refine_exg_in_box（默认开启）。
2. 在每个检测框内自动采样正/负点作为 SAM 的额外 prompt：
   - 框内 ExG 最高的 N_pos 个局部极大值 → 正点（label=1）
   - 框内 ExG 最低的 N_neg 个局部极小值 → 负点（label=0）
   让 SAM 知道框内同时存在"蓝藻"与"水"，而不是把整框当成单一目标。
3. mask 候选选择策略升级：
   - 同时考虑 SAM 自己的 iou_score 与 mask 在 ExG 上的"一致性分数"
     一致性 = mean(ExG[mask]) - mean(ExG[box - mask])
   - 仍保留 max_fill_ratio 上限（默认收紧到 0.6）
4. 其余 IO、画图、容器框过滤等逻辑保持不变。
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


# ---------- 基础工具（与 v1 一致） ----------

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


# ---------- 新增：ExG 与点采样 ----------

def compute_exg(image_bgr: np.ndarray) -> np.ndarray:
    """Excess Green: 2G - R - B. 输入 BGR uint8, 输出 float32 (H, W)."""
    img = image_bgr.astype(np.float32)
    B, G, R = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    return 2.0 * G - R - B


def sample_prompt_points_in_box(
    exg_full: np.ndarray,
    box_xyxy: List[int],
    n_pos: int = 3,
    n_neg: int = 2,
    nms_radius_frac: float = 0.15,
) -> Tuple[List[List[int]], List[int]]:
    """
    在 box 内基于 ExG 采样正/负点。
    - 正点：ExG 最大的 n_pos 个互相距离 > nms_radius 的位置
    - 负点：ExG 最小的 n_neg 个位置（同样做 NMS）
    nms_radius_frac: NMS 半径占 min(box_w, box_h) 的比例，避免点扎堆。
    返回 (points_xy, labels)，坐标是全图坐标系。
    """
    x1, y1, x2, y2 = box_xyxy
    roi = exg_full[y1:y2, x1:x2]
    H, W = roi.shape
    if H < 4 or W < 4:
        # 框太小就只放一个正点在中心
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        return [[cx, cy]], [1]

    radius = max(2, int(min(H, W) * nms_radius_frac))

    def topk_with_nms(arr: np.ndarray, k: int, mode: str) -> List[Tuple[int, int]]:
        """从 arr 中按 mode='max'/'min' 取 k 个互相距离 > radius 的点。返回 [(y, x), ...] (局部坐标)"""
        flat = arr.flatten()
        if mode == "max":
            order = np.argsort(-flat)
        else:
            order = np.argsort(flat)
        picked: List[Tuple[int, int]] = []
        for idx in order:
            y, x = int(idx // W), int(idx % W)
            ok = True
            for py, px in picked:
                if (y - py) ** 2 + (x - px) ** 2 < radius ** 2:
                    ok = False
                    break
            if ok:
                picked.append((y, x))
                if len(picked) >= k:
                    break
        return picked

    pos_pts = topk_with_nms(roi, n_pos, "max")
    neg_pts = topk_with_nms(roi, n_neg, "min")

    points_xy: List[List[int]] = []
    labels: List[int] = []
    for (y, x) in pos_pts:
        points_xy.append([x1 + x, y1 + y])
        labels.append(1)
    for (y, x) in neg_pts:
        points_xy.append([x1 + x, y1 + y])
        labels.append(0)

    # 保底：万一啥都没选出来
    if not points_xy:
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        points_xy = [[cx, cy]]
        labels = [1]

    return points_xy, labels


# ---------- 新增：基于 ExG 一致性的 mask 候选打分 ----------

def pick_mask_with_consistency(
    masks_obj: torch.Tensor,
    iou_scores_obj: Optional[torch.Tensor],
    box_xyxy: List[int],
    exg_full: np.ndarray,
    max_fill_ratio: float = 0.6,
    iou_weight: float = 0.4,
    consistency_weight: float = 0.6,
) -> np.ndarray:
    """
    选 mask 候选：综合 SAM 自带 iou_score 和 mask 在 ExG 上的一致性。
    - consistency = mean(ExG[mask ∩ box]) - mean(ExG[box - mask])
      值越大说明 mask 区域更"绿"、框内剩余区域更"不绿"。
    - 先过 max_fill_ratio 上限；都超就退化为选 consistency 最高者。
    """
    if masks_obj.ndim == 2:
        return masks_obj.detach().cpu().numpy().astype(bool)
    if masks_obj.ndim != 3:
        # 异常维度，直接返回第 0 个
        return masks_obj[0].detach().cpu().numpy().astype(bool)

    x1, y1, x2, y2 = box_xyxy
    box_area = max(1, (x2 - x1) * (y2 - y1))
    in_box = np.zeros(exg_full.shape, dtype=bool)
    in_box[y1:y2, x1:x2] = True
    exg_box_mean_global = float(exg_full[in_box].mean()) if in_box.any() else 0.0

    n = masks_obj.shape[0]
    candidates = []  # (mask, fill_ratio, iou_score, consistency)
    for idx in range(n):
        m = masks_obj[idx].detach().cpu().numpy().astype(bool)
        m_in_box = m & in_box
        fill_ratio = float(m_in_box.sum()) / box_area

        if m_in_box.any() and (in_box & ~m).any():
            mean_in = float(exg_full[m_in_box].mean())
            mean_out = float(exg_full[in_box & ~m].mean())
            consistency = mean_in - mean_out
        elif m_in_box.any():
            # mask 占满整框，没有"框内非 mask"做对比
            mean_in = float(exg_full[m_in_box].mean())
            consistency = mean_in - exg_box_mean_global
        else:
            consistency = -1e9  # 空 mask，弃

        iou_s = 0.0
        if iou_scores_obj is not None and idx < iou_scores_obj.numel():
            iou_s = float(iou_scores_obj[idx].item())

        candidates.append((m, fill_ratio, iou_s, consistency))

    # 一致性归一化到 [0, 1]
    cons_vals = np.array([c[3] for c in candidates], dtype=np.float32)
    if cons_vals.max() > cons_vals.min():
        cons_norm = (cons_vals - cons_vals.min()) / (cons_vals.max() - cons_vals.min())
    else:
        cons_norm = np.ones_like(cons_vals) * 0.5

    iou_vals = np.array([c[2] for c in candidates], dtype=np.float32)
    if iou_vals.max() > iou_vals.min():
        iou_norm = (iou_vals - iou_vals.min()) / (iou_vals.max() - iou_vals.min())
    else:
        iou_norm = np.ones_like(iou_vals) * 0.5

    combined = iou_weight * iou_norm + consistency_weight * cons_norm

    # 先在 fill_ratio <= max_fill_ratio 的候选里挑 combined 最高的
    valid_idx = [i for i, c in enumerate(candidates) if c[1] <= max_fill_ratio]
    if valid_idx:
        best_idx = max(valid_idx, key=lambda i: combined[i])
    else:
        # 全都超过 fill ratio 上限：退化为选 consistency 最高者
        best_idx = int(np.argmax(cons_norm))

    return candidates[best_idx][0]


# ---------- SAM3 推理（核心改动在这里） ----------

def segment_with_sam3(
    image_bgr: np.ndarray,
    image_pil: Image.Image,
    boxes_xyxy: List[List[int]],
    sam_model: Sam3TrackerModel,
    sam_processor: Sam3TrackerProcessor,
    mask_threshold: float = 0.0,
    max_fill_ratio: float = 0.6,
    # 点采样
    use_point_prompts: bool = True,
    n_pos_points: int = 3,
    n_neg_points: int = 2,
    # ExG 后处理
    refine_exg_in_box: bool = True,
    exg_threshold: float = 5.0,
    # mask 一致性打分权重
    iou_weight: float = 0.4,
    consistency_weight: float = 0.6,
    # 形态学
    morph_open_ksize: int = 0,
    morph_close_ksize: int = 0,
) -> np.ndarray:
    image_w, image_h = image_pil.size
    union_mask = np.zeros((image_h, image_w), dtype=bool)

    # 全图 ExG 算一次复用
    exg_full = compute_exg(image_bgr)

    for box in boxes_xyxy:
        x1, y1, x2, y2 = box

        # 构造 prompt
        proc_kwargs = dict(images=image_pil, input_boxes=[[[x1, y1, x2, y2]]], return_tensors="pt")
        if use_point_prompts:
            pts, lbls = sample_prompt_points_in_box(
                exg_full=exg_full,
                box_xyxy=box,
                n_pos=n_pos_points,
                n_neg=n_neg_points,
            )
            # transformers SAM 接口期望 input_points shape [B, N_obj, N_pts, 2]
            # input_labels shape [B, N_obj, N_pts]
            proc_kwargs["input_points"] = [[pts]]
            proc_kwargs["input_labels"] = [[lbls]]

        inputs = sam_processor(**proc_kwargs)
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

        mask = pick_mask_with_consistency(
            masks_obj=masks_obj,
            iou_scores_obj=iou_scores_obj,
            box_xyxy=box,
            exg_full=exg_full,
            max_fill_ratio=max_fill_ratio,
            iou_weight=iou_weight,
            consistency_weight=consistency_weight,
        )

        # ExG 后处理：只保留框内 ExG > 阈值的像素
        if refine_exg_in_box:
            roi_exg = exg_full[y1:y2, x1:x2]
            color_mask = roi_exg > exg_threshold
            mask_roi = mask[y1:y2, x1:x2]
            mask[y1:y2, x1:x2] = mask_roi & color_mask

        # 限制在 box 内
        in_box = np.zeros_like(mask, dtype=bool)
        in_box[y1:y2, x1:x2] = True
        mask = mask & in_box

        union_mask |= mask

    # 全图形态学清理（可选）
    if morph_open_ksize > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_open_ksize, morph_open_ksize))
        union_mask = cv2.morphologyEx(union_mask.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
    if morph_close_ksize > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_close_ksize, morph_close_ksize))
        union_mask = cv2.morphologyEx(union_mask.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)

    return union_mask


# ---------- 可视化 ----------

def overlay_and_draw(
    image_bgr: np.ndarray,
    boxes_xyxy: List[List[int]],
    labels: torch.Tensor,
    scores: torch.Tensor,
    union_mask: np.ndarray,
    mask_alpha: float = 0.45,
    mask_mode: str = "contour",
    summary_position: str = "right",
    debug_points: Optional[List[Tuple[List[List[int]], List[int]]]] = None,
) -> np.ndarray:
    vis = image_bgr.copy()
    if mask_mode == "fill":
        color_mask = np.zeros_like(vis, dtype=np.uint8)
        color_mask[union_mask] = (255, 255, 0)
        vis = cv2.addWeighted(vis, 1.0, color_mask, mask_alpha, 0.0)
    elif mask_mode == "contour":
        mask_u8 = (union_mask.astype(np.uint8) * 255)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 255), 2)

    for i, box in enumerate(boxes_xyxy):
        x1, y1, x2, y2 = box
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
        class_id = int(labels[i].item())
        class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"class_{class_id}"
        text = f"{class_name} {float(scores[i].item()):.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        y0 = max(0, y1 - th - 8)
        cv2.rectangle(vis, (x1, y0), (x1 + tw + 8, y1), (0, 0, 255), -1)
        cv2.putText(vis, text, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    # 调试：画出采样的正/负点
    if debug_points is not None:
        for pts, lbls in debug_points:
            for (x, y), l in zip(pts, lbls):
                color = (0, 255, 0) if l == 1 else (0, 0, 255)
                cv2.circle(vis, (int(x), int(y)), 5, color, -1)
                cv2.circle(vis, (int(x), int(y)), 6, (255, 255, 255), 1)

    h, w = vis.shape[:2]
    algae_pixels = int(union_mask.sum())
    ratio = algae_pixels / float(h * w) if h > 0 and w > 0 else 0.0
    summary = f"SAM3 Algae Ratio: {ratio * 100:.2f}%"
    (tw, th), _ = cv2.getTextSize(summary, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    x = w - tw - 20 if summary_position == "right" else 12
    y = 20 + th
    cv2.rectangle(vis, (x - 8, 10), (x + tw + 8, y + 8), (0, 0, 255), -1)
    cv2.putText(vis, summary, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


# ---------- 检测器加载 ----------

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


# ---------- 单图处理 ----------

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
    sam_max_fill_ratio: float = 0.6,
    use_point_prompts: bool = True,
    n_pos_points: int = 3,
    n_neg_points: int = 2,
    refine_exg_in_box: bool = True,
    exg_threshold: float = 5.0,
    iou_weight: float = 0.4,
    consistency_weight: float = 0.6,
    morph_open_ksize: int = 0,
    morph_close_ksize: int = 0,
    mask_alpha: float = 0.45,
    mask_mode: str = "contour",
    summary_position: str = "right",
    debug_draw_points: bool = False,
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

    debug_points = None
    if boxes_xyxy:
        if debug_draw_points and use_point_prompts:
            exg_full_tmp = compute_exg(image_bgr)
            debug_points = []
            for b in boxes_xyxy:
                pts, lbls = sample_prompt_points_in_box(
                    exg_full=exg_full_tmp,
                    box_xyxy=b,
                    n_pos=n_pos_points,
                    n_neg=n_neg_points,
                )
                debug_points.append((pts, lbls))

        union_mask = segment_with_sam3(
            image_bgr=image_bgr,
            image_pil=image_pil,
            boxes_xyxy=boxes_xyxy,
            sam_model=sam_model,
            sam_processor=sam_processor,
            mask_threshold=mask_threshold,
            max_fill_ratio=sam_max_fill_ratio,
            use_point_prompts=use_point_prompts,
            n_pos_points=n_pos_points,
            n_neg_points=n_neg_points,
            refine_exg_in_box=refine_exg_in_box,
            exg_threshold=exg_threshold,
            iou_weight=iou_weight,
            consistency_weight=consistency_weight,
            morph_open_ksize=morph_open_ksize,
            morph_close_ksize=morph_close_ksize,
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
        debug_points=debug_points,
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
            use_point_prompts=(not args.no_point_prompts),
            n_pos_points=args.n_pos_points,
            n_neg_points=args.n_neg_points,
            refine_exg_in_box=(not args.no_refine_exg),
            exg_threshold=args.exg_threshold,
            iou_weight=args.iou_weight,
            consistency_weight=args.consistency_weight,
            morph_open_ksize=args.morph_open_ksize,
            morph_close_ksize=args.morph_close_ksize,
            mask_alpha=args.mask_alpha,
            mask_mode=args.mask_mode,
            summary_position=args.summary_position,
            debug_draw_points=args.debug_draw_points,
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

    parser = argparse.ArgumentParser(description="DEIMv2 detection + SAM3 mask overlay (single class) v2")
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to detection config")
    parser.add_argument("-r", "--resume", type=str, required=True, help="Path to detection checkpoint")
    parser.add_argument("-i", "--input", type=str, required=True, help="Image file or image directory")
    parser.add_argument("-o", "--output", type=str, default="result_algae_sam3", help="Output directory")

    parser.add_argument("--device", type=str, default="cuda:0", help="Detector device")
    parser.add_argument("--sam_device", type=str, default="auto", help="SAM3 device")
    parser.add_argument("--sam_model_dir", type=str, default="/home/zjl/lxy/sam3", help="Local SAM3 model dir")

    parser.add_argument("--conf_threshold", type=float, default=0.35)
    parser.add_argument("--remove_container_boxes", action="store_true")
    parser.add_argument("--container_min_small_boxes", type=int, default=2)
    parser.add_argument("--container_contain_threshold", type=float, default=0.9)
    parser.add_argument("--container_small_area_ratio_max", type=float, default=0.6)
    parser.add_argument("--container_cross_class", action="store_true")
    parser.add_argument("--remove_duplicates", action="store_true")
    parser.add_argument("--iou_threshold", type=float, default=0.5)

    # SAM 相关
    parser.add_argument("--mask_threshold", type=float, default=0.0,
                        help="SAM mask binarization threshold (logits)")
    parser.add_argument("--sam_max_fill_ratio", type=float, default=0.6,
                        help="收紧默认值 0.9 -> 0.6，避免 mask 涨满整个框")

    # 点采样
    parser.add_argument("--no_point_prompts", action="store_true",
                        help="关闭框内正/负点 prompt 采样")
    parser.add_argument("--n_pos_points", type=int, default=3, help="每个框内正点数量")
    parser.add_argument("--n_neg_points", type=int, default=2, help="每个框内负点数量")

    # ExG 后处理
    parser.add_argument("--no_refine_exg", action="store_true",
                        help="关闭框内 ExG 颜色后处理")
    parser.add_argument("--exg_threshold", type=float, default=5.0,
                        help="ExG > 此值才算蓝藻像素；典型范围 0~20，水面反光场景试 5~15")

    # mask 候选打分权重
    parser.add_argument("--iou_weight", type=float, default=0.4,
                        help="选 mask 时 SAM 自带 iou_score 的权重")
    parser.add_argument("--consistency_weight", type=float, default=0.6,
                        help="选 mask 时 ExG 一致性的权重")

    # 形态学
    parser.add_argument("--morph_open_ksize", type=int, default=0,
                        help="开运算核大小（去孤立小点），0 表示关闭")
    parser.add_argument("--morph_close_ksize", type=int, default=0,
                        help="闭运算核大小（填小洞），0 表示关闭")

    # 可视化
    parser.add_argument("--mask_alpha", type=float, default=0.45)
    parser.add_argument("--mask_mode", choices=["fill", "contour", "none"], default="contour")
    parser.add_argument("--summary_position", choices=["left", "right"], default="right")
    parser.add_argument("--save_mask_png", action="store_true")
    parser.add_argument("--debug_draw_points", action="store_true",
                        help="在结果图上画出采样的正/负点（绿=正，红=负）")

    args = parser.parse_args()
    main(args)