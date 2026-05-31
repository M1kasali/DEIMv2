"""
DEIMv2: Real-Time Object Detection Meets DINOv3
Copyright (c) 2025 The DEIMv2 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Batch inference version with Enhanced NMS + Algae Ratio Segmentation (Union Mask)

说明：
- 将原来的"每个检测框的蓝藻面积"修改为"蓝藻占整张画面的比例"
- 比例定义为：所有检测框内分割得到的蓝藻 mask 做并集后 / 整张图像总像素
- 汇总结果显示在图像左上角或右上角
- 检测框标签仅显示：类别 + 置信度
- 修复大框标签可能画到图像外部的问题

优化说明（新增）：
- 新增 remove_container_boxes：当一个大框包含了足够多的其他小框时，
  认为该大框是冗余误检，删除大框保留小框。
  适用场景：航拍图中模型同时输出一个覆盖全图的大框和若干准确的小框，
  而近景单框图中大框是唯一框，不触发此逻辑，正常保留。
"""

import os
import sys
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageDraw
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from engine.core import YAMLConfig


# ============================================================================
# 类别名称定义（按ID顺序：0, 1, 2, 3, 4, 5）
# ============================================================================
CLASS_NAMES = ['algae']
# ============================================================================

RATIO_EXPORT_RECORDS = []


def segment_algae_mask_in_box(crop_image,
                              h_lower=25, h_upper=95,
                              s_thresh=55, v_thresh=45,
                              adaptive_blocks=[51, 101, 151, 201, 301, 401, 501, 601],
                              adaptive_C=-5,
                              min_area_keep=100,
                              max_dimension=640):
    """
    在裁剪的检测框内进行蓝藻分割，返回与原始 crop 同尺寸的二值 mask
    其中 255 表示蓝藻，0 表示背景
    """
    if crop_image is None or crop_image.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)

    orig_h, orig_w = crop_image.shape[:2]
    proc_image = crop_image
    resized = False

    if max_dimension is not None and max_dimension > 0:
        max_dim = max(orig_h, orig_w)
        if max_dim > max_dimension:
            scale_factor = max_dimension / max_dim
            new_w = max(1, int(orig_w * scale_factor))
            new_h = max(1, int(orig_h * scale_factor))
            proc_image = cv2.resize(crop_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            resized = True

    hsv_image = cv2.cvtColor(proc_image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv_image)

    hue_mask = cv2.inRange(h, h_lower, h_upper)
    _, s_mask = cv2.threshold(s, s_thresh, 255, cv2.THRESH_BINARY)
    _, v_mask = cv2.threshold(v, v_thresh, 255, cv2.THRESH_BINARY)

    adaptive_results = []
    h_crop, w_crop = proc_image.shape[:2]
    max_dim = max(h_crop, w_crop)

    valid_blocks = [bs for bs in adaptive_blocks if bs < max_dim and bs % 2 == 1]
    if not valid_blocks:
        default_block = min(max_dim - 1, 51)
        if default_block < 3:
            default_block = 3
        if default_block % 2 == 0:
            default_block -= 1
        valid_blocks = [default_block]

    for block_size in valid_blocks:
        try:
            adaptive_mask = cv2.adaptiveThreshold(
                s, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                blockSize=block_size,
                C=adaptive_C
            )
            adaptive_results.append(adaptive_mask)
        except cv2.error:
            continue

    if not adaptive_results:
        return np.zeros((orig_h, orig_w), dtype=np.uint8)

    final_mask = adaptive_results[0]
    for mask in adaptive_results[1:]:
        final_mask = cv2.bitwise_or(final_mask, mask)

    final_mask = cv2.bitwise_and(final_mask, s_mask)
    final_mask = cv2.bitwise_and(final_mask, v_mask)
    final_mask = cv2.bitwise_and(final_mask, hue_mask)

    kernel_small = np.ones((3, 3), np.uint8)
    kernel_medium = np.ones((5, 5), np.uint8)
    kernel_large = np.ones((7, 7), np.uint8)

    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel_small, iterations=1)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel_medium, iterations=2)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel_large, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(final_mask, connectivity=8)
    filtered_mask = np.zeros_like(final_mask)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area_keep:
            filtered_mask[labels == i] = 255
    final_mask = filtered_mask

    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel_medium, iterations=1)

    if resized and final_mask.shape[:2] != (orig_h, orig_w):
        final_mask = cv2.resize(final_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    return final_mask


def compute_iou(box1, box2):
    """Compute IoU between two boxes [x1, y1, x2, y2]"""
    if not isinstance(box1, torch.Tensor):
        box1 = torch.tensor(box1)
    if not isinstance(box2, torch.Tensor):
        box2 = torch.tensor(box2)

    x1 = torch.max(box1[0], box2[0])
    y1 = torch.max(box1[1], box2[1])
    x2 = torch.min(box1[2], box2[2])
    y2 = torch.min(box1[3], box2[3])

    inter_area = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area

    iou = inter_area / union_area if union_area > 0 else torch.tensor(0.0)
    return iou.item()


def compute_containment(box1, box2):
    """计算 box2 被 box1 包含的程度"""
    if not isinstance(box1, torch.Tensor):
        box1 = torch.tensor(box1)
    if not isinstance(box2, torch.Tensor):
        box2 = torch.tensor(box2)

    x1 = torch.max(box1[0], box2[0])
    y1 = torch.max(box1[1], box2[1])
    x2 = torch.min(box1[2], box2[2])
    y2 = torch.min(box1[3], box2[3])

    inter_area = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    containment = inter_area / box2_area if box2_area > 0 else torch.tensor(0.0)

    return containment.item()


def remove_container_boxes(boxes, scores, labels,
                           containment_threshold=0.8,
                           min_contained_count=2):
    """
    删除"容器框"：若某个框把至少 min_contained_count 个其他框都高度包含，
    则认为该框是冗余的全图误检框，将其删除，保留被包含的小框。

    逻辑说明：
    - 遍历每个框，统计它高度包含（containment > containment_threshold）了多少其他框
    - 若包含数量 >= min_contained_count，标记为容器框，删除
    - 近景单框图：只有一个框，不存在包含关系，不触发此逻辑，正常保留
    - 航拍多框图：大框包含多个小框，触发删除

    Args:
        boxes: Tensor[N, 4]
        scores: Tensor[N]
        labels: Tensor[N]
        containment_threshold: 小框被大框包含的比例阈值（默认0.8）
        min_contained_count: 至少包含多少个其他框才触发删除（默认2）

    Returns:
        boxes, scores, labels after removing container boxes
    """
    if len(boxes) <= 1:
        # 只有0或1个框，不可能触发容器逻辑，直接返回
        return boxes, scores, labels

    n = len(boxes)
    remove_mask = torch.zeros(n, dtype=torch.bool)

    for i in range(n):
        if remove_mask[i]:
            continue

        contained_count = 0
        for j in range(n):
            if i == j or remove_mask[j]:
                continue
            # 计算 box[j] 被 box[i] 包含的程度
            c = compute_containment(boxes[i], boxes[j])
            if c >= containment_threshold:
                contained_count += 1

        if contained_count >= min_contained_count:
            remove_mask[i] = True
            print(f"  [Container Filter] Removed box {i} "
                  f"(score={scores[i].item():.2f}, "
                  f"contains {contained_count} other boxes, "
                  f"box={[round(v.item()) for v in boxes[i]]})")

    keep_mask = ~remove_mask
    return boxes[keep_mask], scores[keep_mask], labels[keep_mask]


def remove_duplicate_boxes(boxes, scores, labels, iou_threshold=0.5, containment_threshold=0.8,
                           cross_class=False, prefer_larger_box=True):
    """Remove duplicate boxes based on IoU and containment (Enhanced NMS for DETR)"""
    if len(boxes) == 0:
        return boxes, scores, labels

    sorted_indices = torch.argsort(scores, descending=True)
    boxes = boxes[sorted_indices]
    scores = scores[sorted_indices]
    labels = labels[sorted_indices]

    keep_mask = torch.ones(len(boxes), dtype=torch.bool)

    for i in range(len(boxes)):
        if not keep_mask[i]:
            continue

        for j in range(i + 1, len(boxes)):
            if not keep_mask[j]:
                continue

            if not cross_class and labels[i] != labels[j]:
                continue

            iou = compute_iou(boxes[i], boxes[j])
            containment_j_in_i = compute_containment(boxes[i], boxes[j])
            containment_i_in_j = compute_containment(boxes[j], boxes[i])

            area_i = (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1])
            area_j = (boxes[j][2] - boxes[j][0]) * (boxes[j][3] - boxes[j][1])

            should_remove = False
            remove_target = None

            if iou > iou_threshold:
                should_remove = True
                remove_target = j
            elif containment_j_in_i > containment_threshold or containment_i_in_j > containment_threshold:
                should_remove = True
                if prefer_larger_box:
                    if containment_j_in_i > containment_threshold:
                        remove_target = j if area_i >= area_j else i
                    elif containment_i_in_j > containment_threshold:
                        remove_target = i if area_j >= area_i else j
                else:
                    remove_target = j

            if should_remove and remove_target is not None:
                keep_mask[remove_target] = False
                if remove_target == i:
                    break

    return boxes[keep_mask], scores[keep_mask], labels[keep_mask]


def format_ratio_display(ratio_value):
    return f"{ratio_value * 100:.2f}%"


def get_text_size(draw_obj, text, font):
    try:
        text_bbox = draw_obj.textbbox((0, 0), text, font=font)
        return text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]
    except Exception:
        font_size_est = getattr(font, "size", 20)
        return int(len(text) * font_size_est * 0.6), int(font_size_est * 1.2)


def draw_summary_text(draw_obj, summary_text, image_size, font, position='left'):
    img_width, img_height = image_size
    padding = max(10, int(min(img_width, img_height) * 0.015))

    text_width, text_height = get_text_size(draw_obj, summary_text, font)

    if position == 'right':
        x1 = img_width - text_width - 2 * padding
    else:
        x1 = padding

    y1 = padding
    x2 = x1 + text_width + 2 * padding
    y2 = y1 + text_height + 2 * padding

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_width, x2)
    y2 = min(img_height, y2)

    draw_obj.rectangle([x1, y1, x2, y2], fill='red')
    draw_obj.text((x1 + padding, y1 + padding), summary_text, fill='white', font=font)


def draw_label_safely(draw_obj, box, label_text, font, image_size, bg_color='red', text_color='white'):
    """
    安全绘制标签：
    - 优先放在框上方
    - 上方放不下则放在框内顶部
    - 最终强制夹紧到图像边界内
    """
    img_w, img_h = image_size
    x1, y1, x2, y2 = [int(v) for v in box]

    text_w, text_h = get_text_size(draw_obj, label_text, font)

    pad_x = 4
    pad_y = 2
    box_w = text_w + 2 * pad_x
    box_h = text_h + 2 * pad_y

    # 默认：放在框上方
    bg_x1 = x1
    bg_y1 = y1 - box_h
    bg_x2 = bg_x1 + box_w
    bg_y2 = y1

    # 如果上方越界，则放在框内顶部
    if bg_y1 < 0:
        bg_y1 = y1
        bg_y2 = y1 + box_h

    # 如果右侧越界，整体左移
    if bg_x2 > img_w:
        shift = bg_x2 - img_w
        bg_x1 -= shift
        bg_x2 -= shift

    # 如果左侧越界，夹紧到0
    if bg_x1 < 0:
        bg_x2 -= bg_x1
        bg_x1 = 0

    # 如果下方越界，往上挪
    if bg_y2 > img_h:
        shift = bg_y2 - img_h
        bg_y1 -= shift
        bg_y2 -= shift

    # 如果仍上方越界，夹紧
    if bg_y1 < 0:
        bg_y2 -= bg_y1
        bg_y1 = 0

    # 最终防守
    bg_x1 = max(0, min(bg_x1, img_w - 1))
    bg_y1 = max(0, min(bg_y1, img_h - 1))
    bg_x2 = max(bg_x1 + 1, min(bg_x2, img_w))
    bg_y2 = max(bg_y1 + 1, min(bg_y2, img_h))

    text_x = bg_x1 + pad_x
    text_y = bg_y1 + pad_y

    draw_obj.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=bg_color)
    draw_obj.text((text_x, text_y), text=label_text, fill=text_color, font=font)


def compute_total_algae_ratio_union(boxes, orig_img_bgr, seg_max_dimension=640):
    """
    根据检测框，统计整幅图像中的蓝藻占比（按 mask 并集计算）
    占比定义：所有检测框内分割出的蓝藻 mask 做并集后 / 整张图像总像素
    """
    if orig_img_bgr is None:
        return 0.0, 0.0

    img_h, img_w = orig_img_bgr.shape[:2]
    total_pixels_in_frame = float(img_h * img_w)
    if total_pixels_in_frame <= 0:
        return 0.0, 0.0

    full_mask = np.zeros((img_h, img_w), dtype=np.uint8)

    for b in boxes:
        x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])

        x1 = max(0, min(x1, img_w))
        y1 = max(0, min(y1, img_h))
        x2 = max(0, min(x2, img_w))
        y2 = max(0, min(y2, img_h))

        if x2 <= x1 or y2 <= y1:
            continue

        crop_image = orig_img_bgr[y1:y2, x1:x2]
        if crop_image.size == 0:
            continue

        local_mask = segment_algae_mask_in_box(
            crop_image,
            max_dimension=seg_max_dimension
        )

        target_h, target_w = (y2 - y1), (x2 - x1)
        if local_mask.shape[:2] != (target_h, target_w):
            local_mask = cv2.resize(local_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

        roi = full_mask[y1:y2, x1:x2]
        full_mask[y1:y2, x1:x2] = cv2.bitwise_or(roi, local_mask)

    total_algae_pixels = float(np.sum(full_mask == 255))
    total_ratio = total_algae_pixels / total_pixels_in_frame

    return total_algae_pixels, total_ratio


def draw(images, labels, boxes, scores, thrh=0.4, save_paths=None,
         remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8,
         cross_class=False, prefer_larger_box=True,
         remove_containers=True, container_containment_threshold=0.8, min_contained_count=2,
         calculate_algae_area=False, orig_images_bgr=None, seg_max_dimension=640,
         summary_position='left'):
    """Draw bounding boxes on images and show total algae ratio in the corner."""
    if save_paths is None:
        save_paths = [f'torch_results_{i}.jpg' for i in range(len(images))]

    global RATIO_EXPORT_RECORDS

    for i, im in enumerate(images):
        draw_obj = ImageDraw.Draw(im)

        if orig_images_bgr is not None and i < len(orig_images_bgr) and orig_images_bgr[i] is not None:
            orig_h, orig_w = orig_images_bgr[i].shape[:2]
        else:
            orig_w, orig_h = im.size

        img_width_display, img_height = im.size
        img_area_display = img_width_display * img_height
        base_area = 640 * 640
        line_width = max(2, int(4 * (img_area_display / base_area) ** 0.5))
        font_size = max(12, int(20 * (img_area_display / base_area) ** 0.5))
        summary_font_size = max(16, int(24 * (img_area_display / base_area) ** 0.5))

        try:
            from PIL import ImageFont
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
            summary_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", summary_font_size)
        except Exception:
            try:
                font = ImageFont.truetype("arial.ttf", font_size)
                summary_font = ImageFont.truetype("arial.ttf", summary_font_size)
            except Exception:
                font = ImageFont.load_default()
                summary_font = ImageFont.load_default()

        scr = scores[i]
        conf_mask = scr > thrh
        lab = labels[i][conf_mask]
        box = boxes[i][conf_mask]
        scrs = scr[conf_mask]

        num_boxes_before = len(box)
        print(f"Image {i}: {num_boxes_before} boxes after confidence threshold {thrh}")

        # ------------------------------------------------------------------ #
        # Step 1: 容器框过滤（新增）
        #   先于普通 NMS 执行：把"包含了多个小框的大框"删掉，保留小框
        # ------------------------------------------------------------------ #
        if remove_containers and len(box) > 1:
            box, scrs, lab = remove_container_boxes(
                box, scrs, lab,
                containment_threshold=container_containment_threshold,
                min_contained_count=min_contained_count
            )
            print(f"Image {i}: {len(box)} boxes after container removal")

        # ------------------------------------------------------------------ #
        # Step 2: 普通重复框过滤（原有逻辑）
        # ------------------------------------------------------------------ #
        num_boxes_after_container = len(box)
        if remove_duplicates and len(box) > 0:
            box, scrs, lab = remove_duplicate_boxes(
                box, scrs, lab, iou_threshold,
                containment_threshold, cross_class, prefer_larger_box
            )
            nms_type = "cross-class" if cross_class else "per-class"
            size_pref = "prefer-larger" if prefer_larger_box else "prefer-higher-conf"
            print(f"Image {i}: {len(box)} boxes after {nms_type} duplicate removal ({size_pref})")
            print(f"  (IoU threshold={iou_threshold}, Containment threshold={containment_threshold})")
            print(f"  Removed {num_boxes_after_container - len(box)} boxes")

        num_boxes_after = len(box)
        print(f"  Total removed: {num_boxes_before - num_boxes_after} boxes")

        total_algae_pixels = 0.0
        total_ratio = 0.0

        if calculate_algae_area and orig_images_bgr is not None and i < len(orig_images_bgr):
            orig_img_bgr = orig_images_bgr[i]
            if orig_img_bgr is not None:
                print(f"  Calculating algae ratio from union mask of {len(box)} boxes (seg_max_dim={seg_max_dimension})...")
                total_algae_pixels, total_ratio = compute_total_algae_ratio_union(
                    box, orig_img_bgr, seg_max_dimension=seg_max_dimension
                )
                print(f"  Total algae pixels (union): {int(total_algae_pixels)}")
                print(f"  Algae ratio in frame: {format_ratio_display(total_ratio)}")

        for j, b in enumerate(box):
            draw_obj.rectangle(list(b), outline='red', width=line_width)

            class_id = lab[j].item()
            class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f'class_{class_id}'
            label_text = f"{class_name} {round(scrs[j].item(), 2)}"

            draw_label_safely(
                draw_obj=draw_obj,
                box=b,
                label_text=label_text,
                font=font,
                image_size=im.size,
                bg_color='red',
                text_color='white'
            )

        if calculate_algae_area:
            summary_text = f"Algae Ratio: {format_ratio_display(total_ratio)}"
            draw_summary_text(draw_obj, summary_text, im.size, summary_font, position=summary_position)

        im.save(save_paths[i])
        print(
            f"Saved: {save_paths[i]} (Resolution: {img_width_display}x{img_height}, "
            f"Line width: {line_width}px, Font size: {font_size}px)\n"
        )

        if calculate_algae_area:
            output_name = os.path.splitext(os.path.basename(save_paths[i]))[0]
            image_id = output_name[:-7] if output_name.endswith('_result') else output_name
            RATIO_EXPORT_RECORDS.append({
                'image_id': image_id,
                'output_image': save_paths[i],
                'algae_ratio': float(total_ratio),
                'algae_ratio_percent': float(total_ratio) * 100.0,
                'algae_pixels_union': int(total_algae_pixels),
                'box_count_before_nms': int(num_boxes_before),
                'box_count_after_nms': int(num_boxes_after),
            })


def draw_on_frame_fast_with_ratio(frame_pil, labels, boxes, scores, algae_ratio=None, summary_position='left'):
    """快速帧绘制：显示检测框，并在角上显示蓝藻占比。"""
    draw_obj = ImageDraw.Draw(frame_pil)

    img_width, img_height = frame_pil.size
    img_area = img_width * img_height
    base_area = 640 * 640
    line_width = max(2, int(4 * (img_area / base_area) ** 0.5))
    font_size = max(12, int(20 * (img_area / base_area) ** 0.5))
    summary_font_size = max(16, int(24 * (img_area / base_area) ** 0.5))

    try:
        from PIL import ImageFont
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        summary_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", summary_font_size)
    except Exception:
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
            summary_font = ImageFont.truetype("arial.ttf", summary_font_size)
        except Exception:
            font = ImageFont.load_default()
            summary_font = ImageFont.load_default()

    for j, b in enumerate(boxes):
        draw_obj.rectangle(list(b), outline='red', width=line_width)

        class_id = labels[j].item()
        class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f'class_{class_id}'
        label_text = f"{class_name} {round(scores[j].item(), 2)}"

        draw_label_safely(
            draw_obj=draw_obj,
            box=b,
            label_text=label_text,
            font=font,
            image_size=frame_pil.size,
            bg_color='red',
            text_color='white'
        )

    if algae_ratio is not None:
        summary_text = f"Algae Ratio: {format_ratio_display(algae_ratio)}"
        draw_summary_text(draw_obj, summary_text, frame_pil.size, summary_font, position=summary_position)


def process_images_batch(model, device, file_paths, size=(640, 640), output_dir='torch_results',
                         remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8,
                         conf_threshold=0.4, cross_class=False, prefer_larger_box=True,
                         remove_containers=True, container_containment_threshold=0.8, min_contained_count=2,
                         calculate_algae_area=False, seg_max_dimension=640,
                         summary_position='left'):
    """Process multiple images in batch (faster but uses more memory)."""
    os.makedirs(output_dir, exist_ok=True)

    images_pil = []
    orig_images_bgr = []
    orig_sizes = []
    output_paths = []

    print(f"Loading {len(file_paths)} images...")
    for file_path in tqdm(file_paths, desc="Loading images", unit="img"):
        if calculate_algae_area:
            orig_img_bgr = cv2.imread(file_path)
            if orig_img_bgr is not None:
                orig_images_bgr.append(orig_img_bgr)
                im_pil = Image.fromarray(cv2.cvtColor(orig_img_bgr, cv2.COLOR_BGR2RGB))
            else:
                im_pil = Image.open(file_path).convert('RGB')
                orig_images_bgr.append(None)
        else:
            im_pil = Image.open(file_path).convert('RGB')
            orig_images_bgr.append(None)

        w, h = im_pil.size
        images_pil.append(im_pil)
        orig_sizes.append([w, h])

        filename = os.path.basename(file_path)
        name, ext = os.path.splitext(filename)
        output_path = os.path.join(output_dir, f"{name}_result{ext}")
        output_paths.append(output_path)

    transforms = T.Compose([
        T.Resize(size),
        T.ToTensor(),
    ])

    im_data_list = [transforms(im) for im in tqdm(images_pil, desc="Transforming", unit="img")]
    im_data = torch.cat([x.unsqueeze(0) for x in im_data_list], dim=0).to(device)
    orig_sizes_tensor = torch.tensor(orig_sizes).to(device)

    print(f"Running inference on batch of {len(file_paths)} images...")
    with torch.no_grad():
        output = model(im_data, orig_sizes_tensor)
    labels, boxes, scores = output

    draw(images_pil, labels, boxes, scores, thrh=conf_threshold, save_paths=output_paths,
         remove_duplicates=remove_duplicates, iou_threshold=iou_threshold,
         containment_threshold=containment_threshold, cross_class=cross_class,
         prefer_larger_box=prefer_larger_box,
         remove_containers=remove_containers,
         container_containment_threshold=container_containment_threshold,
         min_contained_count=min_contained_count,
         calculate_algae_area=calculate_algae_area, orig_images_bgr=orig_images_bgr,
         seg_max_dimension=seg_max_dimension,
         summary_position=summary_position)
    print(f"Batch processing complete. Results saved to '{output_dir}'")


def process_images_single(model, device, file_paths, size=(640, 640), output_dir='torch_results',
                          remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8,
                          conf_threshold=0.4, cross_class=False, prefer_larger_box=True,
                          remove_containers=True, container_containment_threshold=0.8, min_contained_count=2,
                          calculate_algae_area=False, seg_max_dimension=640,
                          summary_position='left'):
    """Process multiple images one by one (slower but uses less memory)."""
    os.makedirs(output_dir, exist_ok=True)

    transforms = T.Compose([
        T.Resize(size),
        T.ToTensor(),
    ])

    for file_path in tqdm(file_paths, desc="Processing images", unit="img"):
        orig_img_bgr = None
        if calculate_algae_area:
            orig_img_bgr = cv2.imread(file_path)
            if orig_img_bgr is not None:
                im_pil = Image.fromarray(cv2.cvtColor(orig_img_bgr, cv2.COLOR_BGR2RGB))
            else:
                im_pil = Image.open(file_path).convert('RGB')
        else:
            im_pil = Image.open(file_path).convert('RGB')

        w, h = im_pil.size
        orig_size = torch.tensor([[w, h]]).to(device)
        im_data = transforms(im_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(im_data, orig_size)
        labels, boxes, scores = output

        filename = os.path.basename(file_path)
        name, ext = os.path.splitext(filename)
        output_path = os.path.join(output_dir, f"{name}_result{ext}")

        draw([im_pil], labels, boxes, scores, thrh=conf_threshold, save_paths=[output_path],
             remove_duplicates=remove_duplicates, iou_threshold=iou_threshold,
             containment_threshold=containment_threshold, cross_class=cross_class,
             prefer_larger_box=prefer_larger_box,
             remove_containers=remove_containers,
             container_containment_threshold=container_containment_threshold,
             min_contained_count=min_contained_count,
             calculate_algae_area=calculate_algae_area,
             orig_images_bgr=[orig_img_bgr] if orig_img_bgr is not None else [None],
             seg_max_dimension=seg_max_dimension,
             summary_position=summary_position)

    print(f"\nAll images processed. Results saved to '{output_dir}'")


def process_single_image(model, device, file_path, size=(640, 640), output_path='torch_results.jpg',
                         remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8,
                         conf_threshold=0.4, cross_class=False, prefer_larger_box=True,
                         remove_containers=True, container_containment_threshold=0.8, min_contained_count=2,
                         calculate_algae_area=False, seg_max_dimension=640,
                         summary_position='left'):
    """Process a single image."""
    orig_img_bgr = None
    if calculate_algae_area:
        orig_img_bgr = cv2.imread(file_path)
        if orig_img_bgr is not None:
            im_pil = Image.fromarray(cv2.cvtColor(orig_img_bgr, cv2.COLOR_BGR2RGB))
        else:
            im_pil = Image.open(file_path).convert('RGB')
    else:
        im_pil = Image.open(file_path).convert('RGB')

    w, h = im_pil.size
    orig_size = torch.tensor([[w, h]]).to(device)

    transforms = T.Compose([
        T.Resize(size),
        T.ToTensor(),
    ])
    im_data = transforms(im_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(im_data, orig_size)
    labels, boxes, scores = output

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    draw([im_pil], labels, boxes, scores, thrh=conf_threshold, save_paths=[output_path],
         remove_duplicates=remove_duplicates, iou_threshold=iou_threshold,
         containment_threshold=containment_threshold, cross_class=cross_class,
         prefer_larger_box=prefer_larger_box,
         remove_containers=remove_containers,
         container_containment_threshold=container_containment_threshold,
         min_contained_count=min_contained_count,
         calculate_algae_area=calculate_algae_area,
         orig_images_bgr=[orig_img_bgr] if orig_img_bgr is not None else [None],
         seg_max_dimension=seg_max_dimension,
         summary_position=summary_position)
    print(f"Image processing complete. Result saved to '{output_path}'")


def process_video_optimized(model, device, file_path, size=(640, 640), output_path='torch_results.mp4',
                            remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8,
                            conf_threshold=0.4, cross_class=False, prefer_larger_box=True,
                            remove_containers=True, container_containment_threshold=0.8, min_contained_count=2,
                            calculate_algae_area=False,
                            skip_frames=3, scene_threshold=0.3, batch_size=4, seg_max_dimension=640,
                            temporal_smoothing=True, smoothing_alpha=0.7,
                            summary_position='left'):
    """优化的视频处理函数（支持跳帧、关键帧检测、时序平滑）"""
    cap = cv2.VideoCapture(file_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    out = cv2.VideoWriter(output_path, fourcc, fps, (orig_w, orig_h))

    transforms = T.Compose([
        T.Resize(size),
        T.ToTensor(),
    ])

    inference_count = 0
    last_results = None
    last_frame_gray = None

    smoothed_boxes = None
    smoothed_scores = None
    smoothed_labels = None
    smoothed_algae_ratio = None

    print(f"Processing video: {total_frames} frames, {fps:.2f} FPS")
    print(f"Optimization: skip_frames={skip_frames}, scene_threshold={scene_threshold}, seg_max_dim={seg_max_dimension}")
    print(f"Temporal smoothing: {'Enabled' if temporal_smoothing else 'Disabled'} (alpha={smoothing_alpha})")
    print(f"Estimated speedup: {skip_frames}x (if scene stable)")

    with tqdm(total=total_frames, desc="Processing video", unit="frame") as pbar:
        frame_count = 0
        written_frames = 0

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
                        if temporal_smoothing:
                            smoothed_boxes = None
                            smoothed_scores = None
                            smoothed_labels = None
                            smoothed_algae_ratio = None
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

                # 容器框过滤（视频帧）
                if remove_containers and len(box) > 1:
                    box, scrs, lab = remove_container_boxes(
                        box, scrs, lab,
                        containment_threshold=container_containment_threshold,
                        min_contained_count=min_contained_count
                    )

                if remove_duplicates and len(box) > 0:
                    box, scrs, lab = remove_duplicate_boxes(
                        box, scrs, lab, iou_threshold,
                        containment_threshold, cross_class, prefer_larger_box
                    )

                current_algae_ratio = None
                if calculate_algae_area:
                    _, current_algae_ratio = compute_total_algae_ratio_union(
                        box, frame, seg_max_dimension=seg_max_dimension
                    )

                if temporal_smoothing and smoothed_boxes is not None and len(smoothed_boxes) > 0 and len(box) > 0:
                    matched_indices = []
                    used_smooth_indices = set()

                    for i, curr_box in enumerate(box):
                        best_iou = 0
                        best_idx = -1
                        for j, smooth_box in enumerate(smoothed_boxes):
                            if j in used_smooth_indices:
                                continue
                            if lab[i] == smoothed_labels[j]:
                                iou = compute_iou(curr_box, smooth_box)
                                if iou > best_iou and iou > 0.3:
                                    best_iou = iou
                                    best_idx = j

                        if best_idx >= 0:
                            matched_indices.append((i, best_idx))
                            used_smooth_indices.add(best_idx)
                        else:
                            matched_indices.append((i, -1))

                    new_smoothed_boxes = []
                    new_smoothed_scores = []
                    new_smoothed_labels = []

                    for i, prev_idx in matched_indices:
                        if prev_idx >= 0:
                            smoothed_box = smoothing_alpha * box[i] + (1 - smoothing_alpha) * smoothed_boxes[prev_idx]
                            smoothed_score = smoothing_alpha * scrs[i] + (1 - smoothing_alpha) * smoothed_scores[prev_idx]
                        else:
                            smoothed_box = box[i]
                            smoothed_score = scrs[i]

                        new_smoothed_boxes.append(smoothed_box)
                        new_smoothed_scores.append(smoothed_score)
                        new_smoothed_labels.append(lab[i])

                    smoothed_boxes = torch.stack(new_smoothed_boxes) if new_smoothed_boxes else box
                    smoothed_scores = torch.stack(new_smoothed_scores) if new_smoothed_scores else scrs
                    smoothed_labels = torch.stack(new_smoothed_labels) if new_smoothed_labels else lab

                    if calculate_algae_area:
                        if smoothed_algae_ratio is not None and current_algae_ratio is not None:
                            smoothed_algae_ratio = smoothing_alpha * current_algae_ratio + (1 - smoothing_alpha) * smoothed_algae_ratio
                        else:
                            smoothed_algae_ratio = current_algae_ratio if current_algae_ratio is not None else 0.0
                    else:
                        smoothed_algae_ratio = None
                else:
                    smoothed_boxes = box
                    smoothed_scores = scrs
                    smoothed_labels = lab
                    smoothed_algae_ratio = current_algae_ratio if calculate_algae_area else None

                last_results = {
                    'boxes': smoothed_boxes,
                    'scores': smoothed_scores,
                    'labels': smoothed_labels,
                    'algae_ratio': smoothed_algae_ratio
                }

                inference_count += 1

            if last_results is not None and len(last_results['boxes']) > 0:
                frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                draw_on_frame_fast_with_ratio(
                    frame_pil,
                    last_results['labels'],
                    last_results['boxes'],
                    last_results['scores'],
                    algae_ratio=last_results['algae_ratio'],
                    summary_position=summary_position
                )
                frame_out = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
                out.write(frame_out)
                written_frames += 1
            else:
                if calculate_algae_area:
                    frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    draw_on_frame_fast_with_ratio(
                        frame_pil,
                        torch.empty((0,), dtype=torch.long),
                        torch.empty((0, 4)),
                        torch.empty((0,)),
                        algae_ratio=0.0,
                        summary_position=summary_position
                    )
                    frame_out = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
                    out.write(frame_out)
                else:
                    out.write(frame)
                written_frames += 1

            speedup = frame_count / max(inference_count, 1)
            pbar.set_postfix({
                'inferences': inference_count,
                'written': written_frames,
                'speedup': f'{speedup:.1f}x'
            })
            pbar.update(1)

    cap.release()
    out.release()

    speedup = frame_count / max(inference_count, 1)
    print(f"\n{'='*60}")
    print("Video processing complete!")
    print(f"Input frames: {frame_count}")
    print(f"Output frames: {written_frames}")
    print(f"Inferences: {inference_count}")
    print(f"Actual speedup: {speedup:.1f}x")
    print(f"Frame match: {'✓ OK' if written_frames == frame_count else '✗ MISMATCH'}")
    print(f"Result saved to: {output_path}")
    print(f"{'='*60}")


def get_image_files(directory):
    """Get all image files from a directory."""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    image_files = []

    for file in os.listdir(directory):
        if os.path.splitext(file)[1].lower() in image_extensions:
            image_files.append(os.path.join(directory, file))

    return sorted(image_files)


def save_ratio_results(records, output_dir, export_format='csv', export_path=None):
    """Save algae ratio records to CSV and/or JSON."""
    if not records:
        print("No ratio records to export.")
        return

    os.makedirs(output_dir, exist_ok=True)

    export_format = export_format.lower()
    if export_format not in {'csv', 'json', 'both'}:
        raise ValueError(f"Unsupported export format: {export_format}")

    if export_path:
        base_path, ext = os.path.splitext(export_path)
        ext = ext.lower()
    else:
        base_path, ext = "", ""

    if export_format in {'csv', 'both'}:
        if export_path:
            csv_path = export_path if ext == '.csv' else f"{base_path or export_path}.csv"
        else:
            csv_path = os.path.join(output_dir, 'algae_ratio_results.csv')

        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'image_id',
                'output_image',
                'algae_ratio',
                'algae_ratio_percent',
                'algae_pixels_union',
                'box_count_before_nms',
                'box_count_after_nms',
            ])
            writer.writeheader()
            writer.writerows(records)

        print(f"Ratio results exported to CSV: {csv_path}")

    if export_format in {'json', 'both'}:
        if export_path:
            json_path = export_path if ext == '.json' else f"{base_path or export_path}.json"
        else:
            json_path = os.path.join(output_dir, 'algae_ratio_results.json')

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

        print(f"Ratio results exported to JSON: {json_path}")


def main(args):
    """Main function."""
    cfg = YAMLConfig(args.config, resume=args.resume)

    if 'HGNetv2' in cfg.yaml_cfg:
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False

    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        if 'ema' in checkpoint:
            state = checkpoint['ema']['module']
        else:
            state = checkpoint['model']
    else:
        raise AttributeError('Only support resume to load model.state_dict by now.')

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

    print(f"\n{'='*70}")
    print("Class Names:")
    print(f"{'='*70}")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_id}: {class_name}")
    print(f"{'='*70}\n")

    input_path = args.input

    global RATIO_EXPORT_RECORDS
    RATIO_EXPORT_RECORDS = []

    if os.path.isdir(input_path):
        file_paths = get_image_files(input_path)

        if not file_paths:
            print(f"No images found in directory: {input_path}")
            return

        print(f"Found {len(file_paths)} images in directory: {input_path}")

        if args.batch_size > 1 and len(file_paths) > 1:
            for i in range(0, len(file_paths), args.batch_size):
                batch = file_paths[i:i + args.batch_size]
                print(f"\n{'='*60}")
                print(f"Processing batch {i // args.batch_size + 1} ({len(batch)} images)")
                print(f"{'='*60}")
                process_images_batch(model, device, batch, img_size, args.output,
                                     remove_duplicates=args.remove_duplicates,
                                     iou_threshold=args.iou_threshold,
                                     containment_threshold=args.containment_threshold,
                                     conf_threshold=args.conf_threshold,
                                     cross_class=args.cross_class,
                                     prefer_larger_box=args.prefer_larger_box,
                                     remove_containers=args.remove_containers,
                                     container_containment_threshold=args.container_containment_threshold,
                                     min_contained_count=args.min_contained_count,
                                     calculate_algae_area=args.calculate_algae_area,
                                     seg_max_dimension=args.seg_max_dimension,
                                     summary_position=args.summary_position)
        else:
            process_images_single(model, device, file_paths, img_size, args.output,
                                  remove_duplicates=args.remove_duplicates,
                                  iou_threshold=args.iou_threshold,
                                  containment_threshold=args.containment_threshold,
                                  conf_threshold=args.conf_threshold,
                                  cross_class=args.cross_class,
                                  prefer_larger_box=args.prefer_larger_box,
                                  remove_containers=args.remove_containers,
                                  container_containment_threshold=args.container_containment_threshold,
                                  min_contained_count=args.min_contained_count,
                                  calculate_algae_area=args.calculate_algae_area,
                                  seg_max_dimension=args.seg_max_dimension,
                                  summary_position=args.summary_position)

        if args.export_ratio_results:
            if args.calculate_algae_area:
                save_ratio_results(
                    records=RATIO_EXPORT_RECORDS,
                    output_dir=args.output,
                    export_format=args.ratio_results_format,
                    export_path=args.ratio_results_path,
                )
            else:
                print("Skip ratio export: --calculate_algae_area is disabled.")

    elif os.path.isfile(input_path):
        ext = os.path.splitext(input_path)[1].lower()

        if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']:
            output_filename = f"{os.path.splitext(os.path.basename(input_path))[0]}_result{ext}"
            output_path = os.path.join(args.output, output_filename)
            process_single_image(model, device, input_path, img_size, output_path,
                                 remove_duplicates=args.remove_duplicates,
                                 iou_threshold=args.iou_threshold,
                                 containment_threshold=args.containment_threshold,
                                 conf_threshold=args.conf_threshold,
                                 cross_class=args.cross_class,
                                 prefer_larger_box=args.prefer_larger_box,
                                 remove_containers=args.remove_containers,
                                 container_containment_threshold=args.container_containment_threshold,
                                 min_contained_count=args.min_contained_count,
                                 calculate_algae_area=args.calculate_algae_area,
                                 seg_max_dimension=args.seg_max_dimension,
                                 summary_position=args.summary_position)
        else:
            output_filename = f"{os.path.splitext(os.path.basename(input_path))[0]}_result.mp4"
            output_path = os.path.join(args.output, output_filename)
            process_video_optimized(model, device, input_path, img_size, output_path,
                                    remove_duplicates=args.remove_duplicates,
                                    iou_threshold=args.iou_threshold,
                                    containment_threshold=args.containment_threshold,
                                    conf_threshold=args.conf_threshold,
                                    cross_class=args.cross_class,
                                    prefer_larger_box=args.prefer_larger_box,
                                    remove_containers=args.remove_containers,
                                    container_containment_threshold=args.container_containment_threshold,
                                    min_contained_count=args.min_contained_count,
                                    calculate_algae_area=args.calculate_algae_area,
                                    skip_frames=args.skip_frames,
                                    scene_threshold=args.scene_threshold,
                                    batch_size=args.video_batch_size,
                                    seg_max_dimension=args.seg_max_dimension,
                                    temporal_smoothing=args.temporal_smoothing,
                                    smoothing_alpha=args.smoothing_alpha,
                                    summary_position=args.summary_position)

        if args.export_ratio_results:
            if args.calculate_algae_area:
                save_ratio_results(
                    records=RATIO_EXPORT_RECORDS,
                    output_dir=args.output,
                    export_format=args.ratio_results_format,
                    export_path=args.ratio_results_path,
                )
            else:
                print("Skip ratio export: --calculate_algae_area is disabled.")
    else:
        print(f"Error: Invalid input path: {input_path}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='DEIMv2 Inference Tool with Algae Ratio Summary (Union Mask Version)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 单张图片：显示蓝藻占比在右上角
  python torch_inf_algae_ratio.py -c config.yml -r model.pth -i test.jpg \
      --calculate_algae_area --summary_position right

  # 批量图片处理
  python torch_inf_algae_ratio.py -c config.yml -r model.pth -i image_folder/ \
      --calculate_algae_area -b 4 --summary_position left

  # 视频推理（带时序平滑）
  python torch_inf_algae_ratio.py -c config.yml -r model.pth -i video.mp4 \
      --calculate_algae_area --temporal_smoothing --summary_position right

  # 调整分割速度/精度平衡
  python torch_inf_algae_ratio.py -c config.yml -r model.pth -i test.jpg \
      --calculate_algae_area --seg_max_dimension 480

  # 开启容器框过滤（航拍图去除全图大框）
  python torch_inf_algae_ratio.py -c config.yml -r model.pth -i aerial.jpg \
      --remove_containers --min_contained_count 2
        """
    )

    # 基础参数
    parser.add_argument('-c', '--config', type=str, required=True,
                        help='Path to config file')
    parser.add_argument('-r', '--resume', type=str, required=True,
                        help='Path to checkpoint file')
    parser.add_argument('-i', '--input', type=str, required=True,
                        help='Input: image file, video file, or directory of images')
    parser.add_argument('-o', '--output', type=str, default='torch_results',
                        help='Output directory (default: torch_results)')
    parser.add_argument('-d', '--device', type=str, default='cuda:0',
                        help='Device to use (default: cuda:0)')
    parser.add_argument('-b', '--batch_size', type=int, default=1,
                        help='Batch size for processing multiple images (default: 1)')

    # 检测参数
    parser.add_argument('--conf_threshold', type=float, default=0.4,
                        help='Confidence threshold for visualization (default: 0.4)')
    parser.add_argument('--remove_duplicates', action='store_true',
                        help='Enable duplicate removal (disabled by default)')
    parser.add_argument('--iou_threshold', type=float, default=0.5,
                        help='IoU threshold for duplicate removal (default: 0.5)')
    parser.add_argument('--containment_threshold', type=float, default=0.8,
                        help='Containment threshold (default: 0.8 = 80%%)')
    parser.add_argument('--cross_class', action='store_true',
                        help='Enable cross-class duplicate removal')
    parser.add_argument('--no_prefer_larger_box', dest='prefer_larger_box', action='store_false',
                        help='Disable preferring larger boxes (default: enabled)')

    # 容器框过滤参数（新增）
    parser.add_argument('--remove_containers', action='store_true',
                        help='启用容器框过滤：删除包含了多个小框的大框（默认关闭）')
    parser.add_argument('--container_containment_threshold', type=float, default=0.8,
                        help='容器框判定：小框被大框包含的比例阈值 (default: 0.8)')
    parser.add_argument('--min_contained_count', type=int, default=2,
                        help='容器框判定：至少包含多少个其他框才触发删除 (default: 2)')

    # 蓝藻占比参数
    parser.add_argument('--calculate_algae_area', action='store_true',
                        help='Calculate algae ratio in the full frame using the union of segmented masks inside detected boxes')
    parser.add_argument('--seg_max_dimension', type=int, default=640,
                        help='Max dimension for per-box segmentation downsampling (default: 640, set 0 to disable)')
    parser.add_argument('--summary_position', type=str, default='left', choices=['left', 'right'],
                        help='Position of algae ratio summary text (left or right, default: left)')
    parser.add_argument('--export_ratio_results', action='store_true',
                        help='Export per-image algae ratio results to CSV/JSON')
    parser.add_argument('--ratio_results_format', type=str, default='json', choices=['csv', 'json', 'both'],
                        help='Export format for ratio results (default: json)')
    parser.add_argument('--ratio_results_path', type=str, default=None,
                        help='Optional export file path. For both, this is treated as base path')

    # 视频优化参数
    parser.add_argument('--skip_frames', type=int, default=3,
                        help='Process every N frames for video (default: 3)')
    parser.add_argument('--scene_threshold', type=float, default=0.3,
                        help='Scene change threshold for key frame detection (default: 0.3)')
    parser.add_argument('--video_batch_size', type=int, default=4,
                        help='Reserved batch size for video frame processing (default: 4)')
    parser.add_argument('--temporal_smoothing', action='store_true',
                        help='Enable temporal smoothing for video (default: disabled)')
    parser.add_argument('--smoothing_alpha', type=float, default=0.7,
                        help='Smoothing factor (0-1, higher=more responsive, default: 0.7)')

    parser.set_defaults(
        remove_duplicates=False,
        prefer_larger_box=True,
        remove_containers=False,
        calculate_algae_area=False,
        temporal_smoothing=False,
        export_ratio_results=False,
    )

    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("DEIMv2 Inference Configuration (Algae Ratio Union Version, Single-Class)")
    print("=" * 70)
    print(f"Config: {args.config}")
    print(f"Checkpoint: {args.resume}")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Device: {args.device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Confidence threshold: {args.conf_threshold}")

    print(f"\nAlgae ratio calculation: {'Enabled' if args.calculate_algae_area else 'Disabled'}")
    if args.calculate_algae_area:
        seg_text = args.seg_max_dimension if args.seg_max_dimension > 0 else 'Disabled (no downsampling)'
        print(f"  Segmentation max dimension: {seg_text}")
        print(f"  Summary position: {args.summary_position}")
        print("  Ratio definition: union of segmented algae masks inside detected boxes / full image pixels")

    print(f"\nContainer box removal: {'Enabled' if args.remove_containers else 'Disabled'}")
    if args.remove_containers:
        print(f"  Containment threshold: {args.container_containment_threshold}")
        print(f"  Min contained count: {args.min_contained_count}")
        print(f"  Logic: remove a box if it contains >= {args.min_contained_count} other boxes")

    print(f"\nDuplicate removal: {'Enabled' if args.remove_duplicates else 'Disabled'}")
    if args.remove_duplicates:
        print(f"  IoU threshold: {args.iou_threshold}")
        print(f"  Containment threshold: {args.containment_threshold} ({args.containment_threshold * 100:.0f}%)")
        print(f"  Cross-class NMS: {'Enabled' if args.cross_class else 'Disabled'}")
        print(f"  Prefer larger box: {'Enabled' if args.prefer_larger_box else 'Disabled'}")

    is_video = False
    if os.path.isfile(args.input):
        ext = os.path.splitext(args.input)[1].lower()
        if ext not in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']:
            is_video = True

    if is_video:
        print("\nVideo optimization:")
        print(f"  Skip frames: {args.skip_frames}")
        print(f"  Scene threshold: {args.scene_threshold}")
        print(f"  Video batch size: {args.video_batch_size}")
        print(f"  Temporal smoothing: {'Enabled' if args.temporal_smoothing else 'Disabled'}")
        if args.temporal_smoothing:
            print(f"  Smoothing alpha: {args.smoothing_alpha}")

    print("=" * 70 + "\n")

    main(args)