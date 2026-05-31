"""
DEIMv2 algae-ratio video inference with lightweight track persistence.

特性：
- 检测框标签只显示：类别 + 置信度
- 角上只显示整帧蓝藻占比
- 视频模式下增加轻量跟踪：
  - IoU 匹配
  - 短时保活
  - 分数衰减
  - 可选时序平滑

兼容：
- 保留 ratio 版本常用参数
- 兼容旧 area 命令中的 GSD 参数，但当前脚本会忽略这些参数
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm


THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import torch_inf_algae_ratio2 as base


DISPLAY_NAME_MAP = {
    "algae": "蓝藻",
    "bga_particulate": "颗粒状",
    "bga_streaks": "条带状",
    "bga_scum": "油漆状",
    "bga_yellow": "黄藻",
    "bga_white": "白藻",
}


def score_to_float(score):
    if isinstance(score, torch.Tensor):
        return float(score.detach().item())
    return float(score)


def to_tensor_like(value, ref_tensor, dtype=None):
    if isinstance(value, torch.Tensor):
        return value
    kwargs = {"device": ref_tensor.device}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return torch.tensor(value, **kwargs)


def update_tracks(
    tracks,
    det_boxes,
    det_scores,
    det_labels,
    track_iou_threshold=0.3,
    track_max_missing=2,
    track_score_decay=0.9,
    temporal_smoothing=True,
    smoothing_alpha=0.7,
):
    """
    用轻量 IoU 匹配更新轨迹。

    规则：
    - 同类别优先匹配
    - 匹配到则更新框和分数
    - 未匹配旧轨迹进入 missing 状态，最多保留若干次推理
    """
    updated_tracks = []
    matched_track_indices = set()

    for det_idx in range(len(det_boxes)):
        best_track_idx = -1
        best_iou = 0.0

        for track_idx, track in enumerate(tracks):
            if track_idx in matched_track_indices:
                continue
            if det_labels[det_idx] != track["label"]:
                continue

            iou = base.compute_iou(det_boxes[det_idx], track["box"])
            if iou >= track_iou_threshold and iou > best_iou:
                best_iou = iou
                best_track_idx = track_idx

        if best_track_idx >= 0:
            old_track = tracks[best_track_idx]
            if temporal_smoothing:
                new_box = smoothing_alpha * det_boxes[det_idx] + (1 - smoothing_alpha) * old_track["box"]
                new_score = smoothing_alpha * det_scores[det_idx] + (1 - smoothing_alpha) * old_track["score"]
            else:
                new_box = det_boxes[det_idx]
                new_score = det_scores[det_idx]

            updated_tracks.append(
                {
                    "box": new_box,
                    "score": new_score,
                    "label": det_labels[det_idx],
                    "missing": 0,
                }
            )
            matched_track_indices.add(best_track_idx)
        else:
            updated_tracks.append(
                {
                    "box": det_boxes[det_idx],
                    "score": det_scores[det_idx],
                    "label": det_labels[det_idx],
                    "missing": 0,
                }
            )

    for track_idx, track in enumerate(tracks):
        if track_idx in matched_track_indices:
            continue

        next_missing = track["missing"] + 1
        if next_missing <= track_max_missing:
            updated_tracks.append(
                {
                    "box": track["box"],
                    "score": track["score"] * track_score_decay,
                    "label": track["label"],
                    "missing": next_missing,
                }
            )

    updated_tracks.sort(key=lambda item: score_to_float(item["score"]), reverse=True)
    return updated_tracks


def tracks_to_results(tracks):
    if not tracks:
        return (
            torch.empty((0,), dtype=torch.long),
            torch.empty((0, 4), dtype=torch.float32),
            torch.empty((0,), dtype=torch.float32),
        )

    first_box = tracks[0]["box"]
    first_label = tracks[0]["label"]
    first_score = tracks[0]["score"]

    boxes = torch.stack([to_tensor_like(track["box"], first_box) for track in tracks])
    labels = torch.stack(
        [to_tensor_like(track["label"], first_label, dtype=torch.long).long() for track in tracks]
    )
    scores = torch.stack(
        [to_tensor_like(track["score"], first_score, dtype=boxes.dtype).to(boxes.dtype) for track in tracks]
    )
    return labels, boxes, scores


def update_ratio(previous_ratio, current_ratio, temporal_smoothing=True, smoothing_alpha=0.7):
    if current_ratio is None:
        return previous_ratio
    if previous_ratio is None or not temporal_smoothing:
        return current_ratio
    return smoothing_alpha * current_ratio + (1 - smoothing_alpha) * previous_ratio


def get_display_name(label_value):
    if isinstance(label_value, torch.Tensor):
        label_idx = int(label_value.item())
    else:
        label_idx = int(label_value)

    if 0 <= label_idx < len(base.CLASS_NAMES):
        english_name = base.CLASS_NAMES[label_idx]
        return DISPLAY_NAME_MAP.get(english_name, english_name)

    return f"class_{label_idx}"


def load_fonts(font_size, summary_font_size):
    font_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "/usr/share/fonts/truetype/arphic/ukai.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "arial.ttf",
    ]

    from PIL import ImageFont

    for font_path in font_candidates:
        try:
            font = ImageFont.truetype(font_path, font_size)
            summary_font = ImageFont.truetype(font_path, summary_font_size)
            return font, summary_font
        except Exception:
            continue

    try:
        font = ImageFont.load_default()
        summary_font = ImageFont.load_default()
    except Exception:
        raise

    return font, summary_font


def draw_ratio_no_conf(
    images,
    labels,
    boxes,
    scores,
    thrh=0.4,
    save_paths=None,
    remove_duplicates=True,
    iou_threshold=0.5,
    containment_threshold=0.8,
    cross_class=False,
    prefer_larger_box=True,
    calculate_algae_area=False,
    orig_images_bgr=None,
    seg_max_dimension=640,
    summary_position="left",
):
    if save_paths is None:
        save_paths = [f"torch_results_{i}.jpg" for i in range(len(images))]

    for i, im in enumerate(images):
        draw_obj = base.ImageDraw.Draw(im)

        img_width_display, img_height = im.size
        img_area_display = img_width_display * img_height
        base_area = 640 * 640
        line_width = max(2, int(4 * (img_area_display / base_area) ** 0.5))
        font_size = max(12, int(20 * (img_area_display / base_area) ** 0.5))
        summary_font_size = max(16, int(24 * (img_area_display / base_area) ** 0.5))
        font, summary_font = load_fonts(font_size, summary_font_size)

        scr = scores[i]
        conf_mask = scr > thrh
        lab = labels[i][conf_mask]
        box = boxes[i][conf_mask]
        scrs = scr[conf_mask]

        num_boxes_before = len(box)
        print(f"Image {i}: {num_boxes_before} boxes after confidence threshold {thrh}")

        if remove_duplicates and len(box) > 0:
            box, scrs, lab = base.remove_duplicate_boxes(
                box,
                scrs,
                lab,
                iou_threshold,
                containment_threshold,
                cross_class,
                prefer_larger_box,
            )
            num_boxes_after = len(box)
            nms_type = "cross-class" if cross_class else "per-class"
            size_pref = "prefer-larger" if prefer_larger_box else "prefer-higher-conf"
            print(f"Image {i}: {num_boxes_after} boxes after {nms_type} duplicate removal ({size_pref})")
            print(f"  (IoU threshold={iou_threshold}, Containment threshold={containment_threshold})")
            print(f"  Removed {num_boxes_before - num_boxes_after} boxes")

        total_ratio = 0.0
        if calculate_algae_area and orig_images_bgr is not None and i < len(orig_images_bgr):
            orig_img_bgr = orig_images_bgr[i]
            if orig_img_bgr is not None:
                print(f"  Calculating algae ratio from union mask of {len(box)} boxes (seg_max_dim={seg_max_dimension})...")
                _, total_ratio = base.compute_total_algae_ratio_union(
                    box, orig_img_bgr, seg_max_dimension=seg_max_dimension
                )
                print(f"  Algae ratio in frame: {base.format_ratio_display(total_ratio)}")

        for j, b in enumerate(box):
            draw_obj.rectangle(list(b), outline="red", width=line_width)
            label_text = get_display_name(lab[j])
            base.draw_label_safely(
                draw_obj=draw_obj,
                box=b,
                label_text=label_text,
                font=font,
                image_size=im.size,
                bg_color="red",
                text_color="white",
            )

        if calculate_algae_area:
            summary_text = f"蓝藻占比：{base.format_ratio_display(total_ratio)}"
            base.draw_summary_text(draw_obj, summary_text, im.size, summary_font, position=summary_position)

        im.save(save_paths[i])
        print(
            f"Saved: {save_paths[i]} (Resolution: {img_width_display}x{img_height}, "
            f"Line width: {line_width}px, Font size: {font_size}px)\n"
        )


def draw_on_frame_fast_with_ratio_no_conf(frame_pil, labels, boxes, scores, algae_ratio=None, summary_position="left"):
    draw_obj = base.ImageDraw.Draw(frame_pil)

    img_width, img_height = frame_pil.size
    img_area = img_width * img_height
    base_area = 640 * 640
    line_width = max(2, int(4 * (img_area / base_area) ** 0.5))
    font_size = max(12, int(20 * (img_area / base_area) ** 0.5))
    summary_font_size = max(16, int(24 * (img_area / base_area) ** 0.5))
    font, summary_font = load_fonts(font_size, summary_font_size)

    for j, b in enumerate(boxes):
        draw_obj.rectangle(list(b), outline="red", width=line_width)
        label_text = get_display_name(labels[j])
        base.draw_label_safely(
            draw_obj=draw_obj,
            box=b,
            label_text=label_text,
            font=font,
            image_size=frame_pil.size,
            bg_color="red",
            text_color="white",
        )

    if algae_ratio is not None:
        summary_text = f"蓝藻占比：{base.format_ratio_display(algae_ratio)}"
        base.draw_summary_text(draw_obj, summary_text, frame_pil.size, summary_font, position=summary_position)


base.draw = draw_ratio_no_conf
base.draw_on_frame_fast_with_ratio = draw_on_frame_fast_with_ratio_no_conf


def process_video_optimized_tracked(
    model,
    device,
    file_path,
    size=(640, 640),
    output_path="torch_results.mp4",
    remove_duplicates=True,
    iou_threshold=0.5,
    containment_threshold=0.8,
    conf_threshold=0.4,
    cross_class=False,
    prefer_larger_box=True,
    calculate_algae_area=False,
    skip_frames=3,
    scene_threshold=0.3,
    batch_size=4,
    seg_max_dimension=640,
    temporal_smoothing=True,
    smoothing_alpha=0.7,
    summary_position="left",
    track_iou_threshold=0.3,
    track_max_missing=2,
    track_score_decay=0.9,
):
    """视频处理：检测 + 轻量保活跟踪。"""
    del batch_size

    cap = cv2.VideoCapture(file_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    out = cv2.VideoWriter(output_path, fourcc, fps, (orig_w, orig_h))

    transforms = T.Compose(
        [
            T.Resize(size),
            T.ToTensor(),
        ]
    )

    inference_count = 0
    written_frames = 0
    frame_count = 0
    last_frame_gray = None
    last_results = None

    tracks = []
    tracked_algae_ratio = None

    print(f"Processing video: {total_frames} frames, {fps:.2f} FPS")
    print(f"Optimization: skip_frames={skip_frames}, scene_threshold={scene_threshold}, seg_max_dim={seg_max_dimension}")
    print(f"Temporal smoothing: {'Enabled' if temporal_smoothing else 'Disabled'} (alpha={smoothing_alpha})")
    print(
        "Tracking: "
        f"iou_threshold={track_iou_threshold}, "
        f"max_missing={track_max_missing}, "
        f"score_decay={track_score_decay}"
    )
    print(f"Estimated speedup: {skip_frames}x (if scene stable)")

    with tqdm(total=total_frames, desc="Processing video", unit="frame") as pbar:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            should_infer = False

            if frame_count % skip_frames == 1:
                should_infer = True

            if scene_threshold > 0:
                frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame_gray_resized = cv2.resize(frame_gray, (160, 90))

                if last_frame_gray is not None:
                    diff = cv2.absdiff(last_frame_gray, frame_gray_resized)
                    change_ratio = np.sum(diff > 30) / diff.size

                    if change_ratio > scene_threshold:
                        should_infer = True
                        tracks = []
                        tracked_algae_ratio = None
                        last_results = None
                        pbar.write(f"  Scene change detected at frame {frame_count} (change={change_ratio:.2%})")

                last_frame_gray = frame_gray_resized

            if should_infer:
                frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                im_data = transforms(frame_pil).unsqueeze(0).to(device)
                orig_size = torch.tensor([[orig_w, orig_h]]).to(device)

                with torch.no_grad():
                    outputs = model(im_data, orig_size)

                scr = outputs[2][0]
                conf_mask = scr > conf_threshold
                lab = outputs[0][0][conf_mask]
                box = outputs[1][0][conf_mask]
                scrs = scr[conf_mask]

                if remove_duplicates and len(box) > 0:
                    box, scrs, lab = base.remove_duplicate_boxes(
                        box,
                        scrs,
                        lab,
                        iou_threshold,
                        containment_threshold,
                        cross_class,
                        prefer_larger_box,
                    )

                current_algae_ratio = None
                if calculate_algae_area:
                    _, current_algae_ratio = base.compute_total_algae_ratio_union(
                        box,
                        frame,
                        seg_max_dimension=seg_max_dimension,
                    )

                tracks = update_tracks(
                    tracks=tracks,
                    det_boxes=box,
                    det_scores=scrs,
                    det_labels=lab,
                    track_iou_threshold=track_iou_threshold,
                    track_max_missing=track_max_missing,
                    track_score_decay=track_score_decay,
                    temporal_smoothing=temporal_smoothing,
                    smoothing_alpha=smoothing_alpha,
                )

                tracked_algae_ratio = update_ratio(
                    previous_ratio=tracked_algae_ratio,
                    current_ratio=current_algae_ratio,
                    temporal_smoothing=temporal_smoothing,
                    smoothing_alpha=smoothing_alpha,
                )

                draw_labels, draw_boxes, draw_scores = tracks_to_results(tracks)
                last_results = {
                    "labels": draw_labels,
                    "boxes": draw_boxes,
                    "scores": draw_scores,
                    "algae_ratio": tracked_algae_ratio,
                }

                inference_count += 1

            if last_results is not None and len(last_results["boxes"]) > 0:
                frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                base.draw_on_frame_fast_with_ratio(
                    frame_pil,
                    last_results["labels"],
                    last_results["boxes"],
                    last_results["scores"],
                    algae_ratio=last_results["algae_ratio"],
                    summary_position=summary_position,
                )
                frame_out = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
                out.write(frame_out)
            else:
                if calculate_algae_area:
                    frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    base.draw_on_frame_fast_with_ratio(
                        frame_pil,
                        torch.empty((0,), dtype=torch.long),
                        torch.empty((0, 4), dtype=torch.float32),
                        torch.empty((0,), dtype=torch.float32),
                        algae_ratio=tracked_algae_ratio if tracked_algae_ratio is not None else 0.0,
                        summary_position=summary_position,
                    )
                    frame_out = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
                    out.write(frame_out)
                else:
                    out.write(frame)

            written_frames += 1
            speedup = frame_count / max(inference_count, 1)
            active_tracks = len(last_results["boxes"]) if last_results is not None else 0
            pbar.set_postfix(
                {
                    "inferences": inference_count,
                    "tracks": active_tracks,
                    "speedup": f"{speedup:.1f}x",
                }
            )
            pbar.update(1)

    cap.release()
    out.release()

    speedup = frame_count / max(inference_count, 1)
    print(f"\n{'=' * 60}")
    print("Video processing complete!")
    print(f"Input frames: {frame_count}")
    print(f"Output frames: {written_frames}")
    print(f"Inferences: {inference_count}")
    print(f"Actual speedup: {speedup:.1f}x")
    print(f"Frame match: {'✓ OK' if written_frames == frame_count else '✗ MISMATCH'}")
    print(f"Result saved to: {output_path}")
    print(f"{'=' * 60}")


def main(args):
    cfg = base.YAMLConfig(args.config, resume=args.resume)

    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    checkpoint = torch.load(args.resume, map_location="cpu")
    if "ema" in checkpoint:
        state = checkpoint["ema"]["module"]
    else:
        state = checkpoint["model"]

    cfg.model.load_state_dict(state)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)
            return outputs

    device = args.device
    model = Model().to(device)
    model.eval()
    img_size = cfg.yaml_cfg["eval_spatial_size"]

    print(f"\n{'=' * 70}")
    print("Class Names:")
    print(f"{'=' * 70}")
    for class_id, class_name in enumerate(base.CLASS_NAMES):
        print(f"  {class_id}: {class_name}")
    print(f"{'=' * 70}\n")

    input_path = args.input

    if os.path.isdir(input_path):
        file_paths = base.get_image_files(input_path)
        if not file_paths:
            print(f"No images found in directory: {input_path}")
            return

        print(f"Found {len(file_paths)} images in directory: {input_path}")
        if args.batch_size > 1 and len(file_paths) > 1:
            for i in range(0, len(file_paths), args.batch_size):
                batch = file_paths[i:i + args.batch_size]
                print(f"\n{'=' * 60}")
                print(f"Processing batch {i // args.batch_size + 1} ({len(batch)} images)")
                print(f"{'=' * 60}")
                base.process_images_batch(
                    model,
                    device,
                    batch,
                    img_size,
                    args.output,
                    remove_duplicates=args.remove_duplicates,
                    iou_threshold=args.iou_threshold,
                    containment_threshold=args.containment_threshold,
                    conf_threshold=args.conf_threshold,
                    cross_class=args.cross_class,
                    prefer_larger_box=args.prefer_larger_box,
                    calculate_algae_area=args.calculate_algae_area,
                    seg_max_dimension=args.seg_max_dimension,
                    summary_position=args.summary_position,
                )
        else:
            base.process_images_single(
                model,
                device,
                file_paths,
                img_size,
                args.output,
                remove_duplicates=args.remove_duplicates,
                iou_threshold=args.iou_threshold,
                containment_threshold=args.containment_threshold,
                conf_threshold=args.conf_threshold,
                cross_class=args.cross_class,
                prefer_larger_box=args.prefer_larger_box,
                calculate_algae_area=args.calculate_algae_area,
                seg_max_dimension=args.seg_max_dimension,
                summary_position=args.summary_position,
            )
        return

    if not os.path.isfile(input_path):
        print(f"Error: Invalid input path: {input_path}")
        return

    ext = os.path.splitext(input_path)[1].lower()
    if ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"]:
        output_filename = f"{os.path.splitext(os.path.basename(input_path))[0]}_result{ext}"
        output_path = os.path.join(args.output, output_filename)
        base.process_single_image(
            model,
            device,
            input_path,
            img_size,
            output_path,
            remove_duplicates=args.remove_duplicates,
            iou_threshold=args.iou_threshold,
            containment_threshold=args.containment_threshold,
            conf_threshold=args.conf_threshold,
            cross_class=args.cross_class,
            prefer_larger_box=args.prefer_larger_box,
            calculate_algae_area=args.calculate_algae_area,
            seg_max_dimension=args.seg_max_dimension,
            summary_position=args.summary_position,
        )
        return

    output_filename = f"{os.path.splitext(os.path.basename(input_path))[0]}_result.mp4"
    output_path = os.path.join(args.output, output_filename)
    process_video_optimized_tracked(
        model,
        device,
        input_path,
        img_size,
        output_path,
        remove_duplicates=args.remove_duplicates,
        iou_threshold=args.iou_threshold,
        containment_threshold=args.containment_threshold,
        conf_threshold=args.conf_threshold,
        cross_class=args.cross_class,
        prefer_larger_box=args.prefer_larger_box,
        calculate_algae_area=args.calculate_algae_area,
        skip_frames=args.skip_frames,
        scene_threshold=args.scene_threshold,
        batch_size=args.video_batch_size,
        seg_max_dimension=args.seg_max_dimension,
        temporal_smoothing=args.temporal_smoothing,
        smoothing_alpha=args.smoothing_alpha,
        summary_position=args.summary_position,
        track_iou_threshold=args.track_iou_threshold,
        track_max_missing=args.track_max_missing,
        track_score_decay=args.track_score_decay,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="DEIMv2 Inference Tool with Algae Ratio Summary + Track Persistence",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tools/inference/torch_inf_optim1_ratio_track.py -c config.yml -r model.pth -i video.mp4 \
      --calculate_algae_area --temporal_smoothing --track_max_missing 2

  python tools/inference/torch_inf_optim1_ratio_track.py -c config.yml -r model.pth -i video.mp4 \
      --calculate_algae_area --skip_frames 3 --track_iou_threshold 0.35 --track_score_decay 0.92
        """,
    )

    parser.add_argument("-c", "--config", type=str, required=True, help="Path to config file")
    parser.add_argument("-r", "--resume", type=str, required=True, help="Path to checkpoint file")
    parser.add_argument("-i", "--input", type=str, required=True, help="Input: image, video, or image directory")
    parser.add_argument("-o", "--output", type=str, default="torch_results", help="Output directory")
    parser.add_argument("-d", "--device", type=str, default="cuda:0", help="Device to use")
    parser.add_argument("-b", "--batch_size", type=int, default=1, help="Batch size for image folders")

    parser.add_argument("--conf_threshold", type=float, default=0.4, help="Confidence threshold")
    parser.add_argument("--no_remove_duplicates", dest="remove_duplicates", action="store_false")
    parser.add_argument("--iou_threshold", type=float, default=0.5, help="IoU threshold for duplicate removal")
    parser.add_argument("--containment_threshold", type=float, default=0.8, help="Containment threshold")
    parser.add_argument("--cross_class", action="store_true", help="Enable cross-class duplicate removal")
    parser.add_argument("--no_prefer_larger_box", dest="prefer_larger_box", action="store_false")

    parser.add_argument(
        "--calculate_algae_area",
        action="store_true",
        help="Calculate full-frame algae ratio from the union of masks inside detection boxes",
    )
    parser.add_argument(
        "--seg_max_dimension",
        type=int,
        default=640,
        help="Max dimension for per-box segmentation downsampling",
    )
    parser.add_argument(
        "--summary_position",
        type=str,
        default="left",
        choices=["left", "right"],
        help="Position of algae ratio summary text",
    )

    parser.add_argument("--skip_frames", type=int, default=3, help="Process every N frames for video")
    parser.add_argument("--scene_threshold", type=float, default=0.3, help="Scene change threshold")
    parser.add_argument("--video_batch_size", type=int, default=4, help="Reserved video batch size")
    parser.add_argument("--temporal_smoothing", action="store_true", help="Enable temporal smoothing")
    parser.add_argument("--smoothing_alpha", type=float, default=0.7, help="Temporal smoothing alpha")

    parser.add_argument("--track_iou_threshold", type=float, default=0.3, help="IoU threshold for track matching")
    parser.add_argument("--track_max_missing", type=int, default=2, help="How many inference rounds a missing track survives")
    parser.add_argument("--track_score_decay", type=float, default=0.9, help="Score decay applied while a track is kept alive")

    parser.add_argument("--convert_to_m2", action="store_true", help="Ignored compatibility flag")
    parser.add_argument("--altitude", type=float, default=120.0, help="Ignored compatibility argument")
    parser.add_argument("--sensor_width", type=float, default=9.6, help="Ignored compatibility argument")
    parser.add_argument("--focal_length", type=float, default=6.7, help="Ignored compatibility argument")

    parser.set_defaults(
        remove_duplicates=True,
        prefer_larger_box=True,
        calculate_algae_area=False,
        temporal_smoothing=False,
    )

    args = parser.parse_args()

    if args.convert_to_m2:
        print("Compatibility note: --convert_to_m2 is ignored in ratio mode.")
    if any(
        [
            args.altitude != 120.0,
            args.sensor_width != 9.6,
            args.focal_length != 6.7,
        ]
    ):
        print("Compatibility note: camera/GSD arguments are ignored in ratio mode.")

    print("\n" + "=" * 70)
    print("DEIMv2 Inference Configuration (Algae Ratio + Track Persistence)")
    print("=" * 70)
    print(f"Config: {args.config}")
    print(f"Checkpoint: {args.resume}")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Device: {args.device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Confidence threshold: {args.conf_threshold}")
    print(f"Algae ratio calculation: {'Enabled' if args.calculate_algae_area else 'Disabled'}")
    if args.calculate_algae_area:
        seg_text = args.seg_max_dimension if args.seg_max_dimension > 0 else "Disabled (no downsampling)"
        print(f"  Segmentation max dimension: {seg_text}")
        print(f"  Summary position: {args.summary_position}")
    print(f"Duplicate removal: {'Enabled' if args.remove_duplicates else 'Disabled'}")
    print(f"Tracking IoU threshold: {args.track_iou_threshold}")
    print(f"Tracking max missing: {args.track_max_missing}")
    print(f"Tracking score decay: {args.track_score_decay}")

    is_video = False
    if os.path.isfile(args.input):
        ext = os.path.splitext(args.input)[1].lower()
        if ext not in [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"]:
            is_video = True

    if is_video:
        print("Video optimization:")
        print(f"  Skip frames: {args.skip_frames}")
        print(f"  Scene threshold: {args.scene_threshold}")
        print(f"  Temporal smoothing: {'Enabled' if args.temporal_smoothing else 'Disabled'}")
        if args.temporal_smoothing:
            print(f"  Smoothing alpha: {args.smoothing_alpha}")

    print("=" * 70 + "\n")
    main(args)
