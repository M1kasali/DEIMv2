"""
DEIMv2 + SAM3 concept segmentation test script (single class).

Pipeline:
1. DEIMv2 detects coarse algae boxes.
2. SAM3 concept model segments regions matching a text prompt.
3. Keep only SAM3 concept masks that overlap detection boxes, then clip masks
   to the detection box union.

This is different from torch_inf_sam3_singlecls.py, which uses
Sam3TrackerModel with box prompts only.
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
from transformers import Sam3Model, Sam3Processor

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from engine.core import YAMLConfig


CLASS_NAMES = ["algae"]


def get_image_files(directory: str) -> List[str]:
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    return sorted(
        os.path.join(directory, name)
        for name in os.listdir(directory)
        if os.path.splitext(name)[1].lower() in image_extensions
    )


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

    inter = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return (inter / union).item() if union > 0 else 0.0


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


def build_box_union_mask(boxes_xyxy: List[List[int]], height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in boxes_xyxy:
        mask[y1:y2, x1:x2] = True
    return mask


def as_numpy_masks(masks) -> np.ndarray:
    if masks is None:
        return np.zeros((0, 0, 0), dtype=bool)
    if torch.is_tensor(masks):
        masks = masks.detach().cpu().numpy()
    masks = np.asarray(masks)
    if masks.ndim == 2:
        masks = masks[None, :, :]
    return masks.astype(bool)


def move_to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, (list, tuple)):
        return type(value)(move_to_cpu(v) for v in value)
    if isinstance(value, dict):
        return {k: move_to_cpu(v) for k, v in value.items()}
    return value


def model_output_to_cpu(outputs):
    if hasattr(outputs, "items"):
        data = {k: move_to_cpu(v) for k, v in outputs.items()}
    else:
        data = {
            k: move_to_cpu(v)
            for k, v in vars(outputs).items()
            if not k.startswith("_")
        }
    return outputs.__class__(**data)


def segment_concept_with_sam3(
    image_pil: Image.Image,
    boxes_xyxy: List[List[int]],
    sam_model: Sam3Model,
    sam_processor: Sam3Processor,
    text_prompt: str,
    concept_score_threshold: float,
    concept_mask_threshold: float,
    min_mask_box_overlap: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    width, height = image_pil.size
    if not boxes_xyxy:
        empty = np.zeros((height, width), dtype=bool)
        return empty, empty, 0

    inputs = sam_processor(images=image_pil, text=text_prompt, return_tensors="pt").to(sam_model.device)

    with torch.no_grad():
        outputs = sam_model(**inputs)

    outputs = model_output_to_cpu(outputs)
    target_sizes = inputs.get("original_sizes").detach().cpu().tolist()
    del inputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results = sam_processor.post_process_instance_segmentation(
        outputs,
        threshold=concept_score_threshold,
        mask_threshold=concept_mask_threshold,
        target_sizes=target_sizes,
    )[0]

    masks = as_numpy_masks(results.get("masks"))
    if masks.size == 0:
        empty = np.zeros((height, width), dtype=bool)
        return empty, empty, 0

    box_union = build_box_union_mask(boxes_xyxy, height, width)
    concept_union = np.zeros((height, width), dtype=bool)
    union_mask = np.zeros((height, width), dtype=bool)

    for mask in masks:
        if mask.shape != box_union.shape:
            mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)

        mask_area = int(mask.sum())
        if mask_area <= 0:
            continue

        concept_union |= mask
        overlap = mask & box_union
        overlap_ratio = float(overlap.sum() / mask_area)
        if overlap_ratio >= min_mask_box_overlap:
            union_mask |= overlap

    return union_mask, concept_union, int(len(masks))


def overlay_and_draw(
    image_bgr: np.ndarray,
    boxes_xyxy: List[List[int]],
    labels: torch.Tensor,
    scores: torch.Tensor,
    union_mask: np.ndarray,
    summary_position: str = "right",
) -> np.ndarray:
    vis = image_bgr.copy()
    mask_u8 = union_mask.astype(np.uint8) * 255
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

    h, w = vis.shape[:2]
    ratio = float(union_mask.sum() / max(1, h * w))
    summary = f"SAM3 Concept Ratio: {ratio * 100:.2f}%"
    (tw, th), _ = cv2.getTextSize(summary, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    x = w - tw - 20 if summary_position == "right" else 12
    y = 20 + th
    cv2.rectangle(vis, (x - 8, 10), (x + tw + 8, y + 8), (0, 0, 255), -1)
    cv2.putText(vis, summary, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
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
            return self.postprocessor(outputs, orig_target_sizes)

    det_device = resolve_device(args.device)
    model = Detector().to(det_device).eval()
    return model, det_device, cfg.yaml_cfg["eval_spatial_size"]


def process_one_image(
    file_path: str,
    detector: nn.Module,
    det_device: str,
    sam_model: Sam3Model,
    sam_processor: Sam3Processor,
    img_size,
    args,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    image_bgr = cv2.imread(file_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {file_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(image_rgb)
    width, height = image_pil.size

    transforms = T.Compose([T.Resize(img_size), T.ToTensor()])
    im_data = transforms(image_pil).unsqueeze(0).to(det_device)
    orig_size = torch.tensor([[width, height]], device=det_device)

    with torch.no_grad():
        labels, boxes, scores = detector(im_data, orig_size)

    scores_i = scores[0]
    keep = scores_i > args.conf_threshold
    labels_i = labels[0][keep]
    boxes_i = boxes[0][keep]
    scores_i = scores_i[keep]

    if args.remove_duplicates and len(boxes_i) > 0:
        boxes_i, scores_i, labels_i = remove_duplicate_boxes(
            boxes_i,
            scores_i,
            labels_i,
            iou_threshold=args.iou_threshold,
        )

    boxes_xyxy = []
    keep_idx = []
    for idx, box in enumerate(boxes_i):
        clipped = clip_box_xyxy(box, width, height)
        if clipped is not None:
            boxes_xyxy.append(clipped)
            keep_idx.append(idx)

    if keep_idx:
        idx_tensor = torch.tensor(keep_idx, dtype=torch.long, device=labels_i.device)
        labels_i = labels_i[idx_tensor]
        scores_i = scores_i[idx_tensor]
    else:
        labels_i = labels_i[:0]
        scores_i = scores_i[:0]

    union_mask, concept_union, concept_count = segment_concept_with_sam3(
        image_pil=image_pil,
        boxes_xyxy=boxes_xyxy,
        sam_model=sam_model,
        sam_processor=sam_processor,
        text_prompt=args.text_prompt,
        concept_score_threshold=args.concept_score_threshold,
        concept_mask_threshold=args.concept_mask_threshold,
        min_mask_box_overlap=args.min_mask_box_overlap,
    )

    vis = overlay_and_draw(
        image_bgr=image_bgr,
        boxes_xyxy=boxes_xyxy,
        labels=labels_i,
        scores=scores_i,
        union_mask=union_mask,
        summary_position=args.summary_position,
    )
    return vis, union_mask, concept_union, concept_count


def main(args):
    detector, det_device, img_size = load_detector(args)
    sam_device = resolve_device(args.sam_device)

    print(f"[INFO] Detector device: {det_device}")
    print(f"[INFO] SAM3 concept device: {sam_device}")
    print(f"[INFO] Text prompt: {args.text_prompt}")
    print(f"[INFO] Loading SAM3 from: {args.sam_model_dir}")
    sam_model = Sam3Model.from_pretrained(args.sam_model_dir).to(sam_device).eval()
    sam_processor = Sam3Processor.from_pretrained(args.sam_model_dir)

    if os.path.isdir(args.input):
        file_paths = get_image_files(args.input)
    elif os.path.isfile(args.input):
        file_paths = [args.input]
    else:
        raise FileNotFoundError(f"Invalid input path: {args.input}")

    if not file_paths:
        raise ValueError("No image files found.")

    os.makedirs(args.output, exist_ok=True)
    print(f"[INFO] Found {len(file_paths)} image(s).")

    for file_path in tqdm(file_paths, desc="Processing", unit="img"):
        vis, union_mask, concept_union, concept_count = process_one_image(
            file_path=file_path,
            detector=detector,
            det_device=det_device,
            sam_model=sam_model,
            sam_processor=sam_processor,
            img_size=img_size,
            args=args,
        )

        name, ext = os.path.splitext(os.path.basename(file_path))
        cv2.imwrite(os.path.join(args.output, f"{name}_sam3_concept_result{ext}"), vis)
        if args.debug_concept:
            print(f"[DEBUG] {name}: concept instances before box filtering = {concept_count}")
            cv2.imwrite(
                os.path.join(args.output, f"{name}_sam3_concept_raw.png"),
                concept_union.astype(np.uint8) * 255,
            )
        if args.save_mask_png:
            cv2.imwrite(os.path.join(args.output, f"{name}_sam3_concept_mask.png"), union_mask.astype(np.uint8) * 255)

    print(f"[OK] Done. Results saved in: {args.output}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DEIMv2 detection + SAM3 text concept segmentation")
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to detection config")
    parser.add_argument("-r", "--resume", type=str, required=True, help="Path to detection checkpoint")
    parser.add_argument("-i", "--input", type=str, required=True, help="Image file or image directory")
    parser.add_argument("-o", "--output", type=str, default="result_algae_sam3_concept", help="Output directory")

    parser.add_argument("--device", type=str, default="cuda:0", help="Detector device")
    parser.add_argument("--sam_device", type=str, default="auto", help="SAM3 device")
    parser.add_argument("--sam_model_dir", type=str, default="/home/zjl/lxy/sam3", help="Local SAM3 model dir")

    parser.add_argument("--text_prompt", type=str, default="algae", help="SAM3 concept text prompt")
    parser.add_argument("--conf_threshold", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--concept_score_threshold", type=float, default=0.3, help="SAM3 instance score threshold")
    parser.add_argument("--concept_mask_threshold", type=float, default=0.5, help="SAM3 mask threshold")
    parser.add_argument("--min_mask_box_overlap", type=float, default=0.05, help="Keep concept mask if this ratio overlaps detection boxes")
    parser.add_argument("--remove_duplicates", action="store_true", help="Enable simple duplicate removal")
    parser.add_argument("--iou_threshold", type=float, default=0.5, help="IoU threshold for duplicate removal")
    parser.add_argument("--summary_position", choices=["left", "right"], default="right", help="Summary text position")
    parser.add_argument("--save_mask_png", action="store_true", help="Also save binary mask png")
    parser.add_argument("--debug_concept", action="store_true", help="Save raw SAM3 concept mask before box filtering")

    main(parser.parse_args())
