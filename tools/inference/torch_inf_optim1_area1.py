"""
DEIMv2: Real-Time Object Detection Meets DINOv3
Copyright (c) 2025 The DEIMv2 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Batch inference version with Enhanced NMS + Algae Area Segmentation + Dynamic GSD Calculation (m²)
✅ FIXED: GSD calculation now correctly handles unit conversion (1000x bug fixed)
"""

import os
import sys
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
CLASS_NAMES = ['algae', 'bga_particulate', 'bga_streaks', 'bga_scum', 'bga_yellow', 'bga_white']
# ============================================================================


def calculate_gsd_dynamic(image_width_px, 
                         altitude_m=120, 
                         sensor_width_mm=9.6, 
                         focal_length_mm=6.7):
    """
    动态计算 GSD（地面采样距离）- ✅ 修复了单位转换错误
    
    Args:
        image_width_px: 图像宽度（像素）- 必须是原始完整图像的宽度！
        altitude_m: 飞行高度（米）
        sensor_width_mm: 传感器宽度（毫米）
        focal_length_mm: 焦距（毫米）
    
    Returns:
        gsd_cm_per_pixel: GSD（厘米/像素）
    
    公式：GSD = (H × SW / f) / W
    
    修复说明：
    - 之前：real_width_m = (sensor_width_mm / 1000) × (altitude_m / focal_length_mm)
      结果：0.172 m（错误，少了1000倍）
    - 现在：real_width_m = (sensor_width_mm / 1000) × (altitude_m / (focal_length_mm / 1000))
      结果：171.94 m（正确）
    """
    # ✅ 方法1：全部转换为米（推荐）
    sensor_width_m = sensor_width_mm / 1000.0
    focal_length_m = focal_length_mm / 1000.0  # ⚠️ 关键修复：焦距也要转成米！
    
    # 计算地面视野宽度（米）
    ground_width_m = (altitude_m / focal_length_m) * sensor_width_m
    
    # 计算 GSD（米/像素）
    gsd_m_per_px = ground_width_m / image_width_px
    
    # 转换为厘米/像素（便于理解）
    gsd_cm_per_px = gsd_m_per_px * 100
    
    return gsd_cm_per_px


def pixels_to_square_meters(area_pixels, gsd_cm_per_pixel):
    """
    将像素面积转换为平方米
    
    Args:
        area_pixels: 像素面积
        gsd_cm_per_pixel: GSD（厘米/像素）
    
    Returns:
        area_m2: 平方米面积
    """
    gsd_m_per_px = gsd_cm_per_pixel / 100.0
    area_m2 = area_pixels * (gsd_m_per_px ** 2)
    return area_m2


def segment_algae_in_box(crop_image,
                         h_lower=25, h_upper=95,
                         s_thresh=55, v_thresh=45,
                         adaptive_blocks=[51, 101, 151, 201, 301, 401, 501, 601],
                         adaptive_C=-5,
                         min_area_keep=100,
                         max_dimension=640,
                         scale_result=True,
                         convert_to_m2=False,
                         original_image_width_px=None,
                         altitude_m=120,
                         sensor_width_mm=9.6,
                         focal_length_mm=6.7):
    """
    在裁剪的检测框内进行蓝藻分割，返回蓝藻面积（像素或平方米）
    
    Args:
        convert_to_m2: 是否转换为平方米（默认False，返回像素）
        original_image_width_px: 原始完整图像的宽度（不是裁剪框宽度！）用于计算 GSD
        altitude_m: 飞行高度（米）
        sensor_width_mm: 传感器宽度（毫米）
        focal_length_mm: 焦距（毫米）
    
    Returns:
        algae_area: 蓝藻面积（像素或平方米）
    """
    if crop_image is None or crop_image.size == 0:
        return 0.0
    
    # 🔧 下采样优化
    orig_h, orig_w = crop_image.shape[:2]
    scale_factor = 1.0
    
    if max_dimension is not None and max_dimension > 0:
        max_dim = max(orig_h, orig_w)
        if max_dim > max_dimension:
            scale_factor = max_dimension / max_dim
            new_w = int(orig_w * scale_factor)
            new_h = int(orig_h * scale_factor)
            crop_image = cv2.resize(crop_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # --- 1. 转换到HSV颜色空间 ---
    hsv_image = cv2.cvtColor(crop_image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv_image)

    # --- 2. 色相/饱和度/亮度基础掩膜 ---
    hue_mask = cv2.inRange(h, h_lower, h_upper)
    _, s_mask = cv2.threshold(s, s_thresh, 255, cv2.THRESH_BINARY)
    _, v_mask = cv2.threshold(v, v_thresh, 255, cv2.THRESH_BINARY)

    # --- 3. 多尺度自适应阈值 ---
    adaptive_results = []
    h_crop, w_crop = crop_image.shape[:2]
    max_dim = max(h_crop, w_crop)
    
    valid_blocks = [bs for bs in adaptive_blocks if bs < max_dim and bs % 2 == 1]
    if not valid_blocks:
        default_block = min(max_dim - 1, 51)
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
        return 0.0
    
    final_mask = adaptive_results[0]
    for mask in adaptive_results[1:]:
        final_mask = cv2.bitwise_or(final_mask, mask)

    final_mask = cv2.bitwise_and(final_mask, s_mask)
    final_mask = cv2.bitwise_and(final_mask, v_mask)
    final_mask = cv2.bitwise_and(final_mask, hue_mask)

    # --- 4. 形态学：去噪与平滑 ---
    kernel_small = np.ones((3, 3), np.uint8)
    kernel_medium = np.ones((5, 5), np.uint8)
    kernel_large = np.ones((7, 7), np.uint8)

    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel_small, iterations=1)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel_medium, iterations=2)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel_large, iterations=2)

    # --- 5. 面积过滤 ---
    adjusted_min_area = max(1, int(min_area_keep * (scale_factor ** 2)))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(final_mask, connectivity=8)
    filtered_mask = np.zeros_like(final_mask)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= adjusted_min_area:
            filtered_mask[labels == i] = 255
    final_mask = filtered_mask

    # --- 6. 最后平滑 ---
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel_medium, iterations=1)

    # --- 7. 统计蓝藻像素数量 ---
    algae_pixel_count = np.sum(final_mask == 255)
    
    # ✅ 还原到原始尺寸的像素数量（如果进行了下采样）
    if scale_result and scale_factor < 1.0:
        algae_pixel_count = int(algae_pixel_count / (scale_factor ** 2))
    
    # 🆕 转换为平方米
    if convert_to_m2 and original_image_width_px is not None:
        # ✅ 使用原始完整图像宽度计算 GSD（不是裁剪框宽度！）
        gsd_cm = calculate_gsd_dynamic(original_image_width_px, altitude_m, 
                                       sensor_width_mm, focal_length_mm)
        # 像素面积转平方米
        area_m2 = pixels_to_square_meters(algae_pixel_count, gsd_cm)
        return area_m2
    
    return float(algae_pixel_count)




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
    """计算box2被box1包含的程度"""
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
                if containment_j_in_i > containment_threshold:
                    remove_target = j if prefer_larger_box and area_i > area_j else j
                elif containment_i_in_j > containment_threshold:
                    remove_target = i if prefer_larger_box and area_j > area_i else j
            
            if should_remove and remove_target is not None:
                keep_mask[remove_target] = False
    
    return boxes[keep_mask], scores[keep_mask], labels[keep_mask]


def format_area_display(area_value, is_m2=False):
    """格式化面积显示"""
    if is_m2:
        return f"{area_value:.4f}m²"
    else:
        return f"{int(area_value)}px"


def draw(images, labels, boxes, scores, thrh=0.4, save_paths=None, 
         remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8, 
         cross_class=False, prefer_larger_box=True, 
         calculate_algae_area=False, orig_images_bgr=None, seg_max_dimension=640,
         convert_to_m2=False, altitude_m=120, sensor_width_mm=9.6, focal_length_mm=6.7):
    """Draw bounding boxes on images with adaptive line width and font size"""
    if save_paths is None:
        save_paths = [f'torch_results_{i}.jpg' for i in range(len(images))]
    
    for i, im in enumerate(images):
        draw_obj = ImageDraw.Draw(im)
        
        # ✅ 修复：从原始BGR图像获取真实宽度
        if orig_images_bgr is not None and i < len(orig_images_bgr) and orig_images_bgr[i] is not None:
            orig_h, orig_w = orig_images_bgr[i].shape[:2]
            img_width = orig_w  # ✅ 使用原始图像宽度
        else:
            img_width, _ = im.size  # 回退方案
        
        img_width_display, img_height = im.size  # 用于显示
        img_area = img_width_display * img_height
        base_area = 640 * 640
        line_width = max(2, int(4 * (img_area / base_area) ** 0.5))
        font_size = max(12, int(20 * (img_area / base_area) ** 0.5))
        
        try:
            from PIL import ImageFont
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        except:
            try:
                font = ImageFont.truetype("arial.ttf", font_size)
            except:
                font = ImageFont.load_default()
        
        scr = scores[i]
        conf_mask = scr > thrh
        lab = labels[i][conf_mask]
        box = boxes[i][conf_mask]
        scrs = scr[conf_mask]
        
        num_boxes_before = len(box)
        print(f"Image {i}: {num_boxes_before} boxes after confidence threshold {thrh}")
        
        if remove_duplicates and len(box) > 0:
            box, scrs, lab = remove_duplicate_boxes(box, scrs, lab, iou_threshold, 
                                                    containment_threshold, cross_class, prefer_larger_box)
            num_boxes_after = len(box)
            nms_type = "cross-class" if cross_class else "per-class"
            size_pref = "prefer-larger" if prefer_larger_box else "prefer-higher-conf"
            print(f"Image {i}: {num_boxes_after} boxes after {nms_type} duplicate removal ({size_pref})")
            print(f"  (IoU threshold={iou_threshold}, Containment threshold={containment_threshold})")
            print(f"  Removed {num_boxes_before - num_boxes_after} boxes")

        algae_areas = []
        if calculate_algae_area and orig_images_bgr is not None and i < len(orig_images_bgr):
            orig_img_bgr = orig_images_bgr[i]
            if orig_img_bgr is not None:
                unit_str = "m²" if convert_to_m2 else "px"
                print(f"  Calculating algae areas for {len(box)} boxes (max_dim={seg_max_dimension}, unit={unit_str})...")
                
                # 🆕 计算当前图像的 GSD（用于调试）
                if convert_to_m2:
                    gsd_cm = calculate_gsd_dynamic(img_width, altitude_m, sensor_width_mm, focal_length_mm)
                    print(f"  GSD = {gsd_cm:.2f} cm/px (altitude={altitude_m}m, image_width={img_width}px)")
                
                for box_idx, b in enumerate(box):
                    x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
                    h, w = orig_img_bgr.shape[:2]
                    x1 = max(0, min(x1, w))
                    y1 = max(0, min(y1, h))
                    x2 = max(0, min(x2, w))
                    y2 = max(0, min(y2, h))
                    
                    crop_image = orig_img_bgr[y1:y2, x1:x2]
                    if crop_image.size > 0:
                        algae_area = segment_algae_in_box(
                            crop_image,
                            max_dimension=seg_max_dimension,
                            scale_result=True,
                            convert_to_m2=convert_to_m2,
                            original_image_width_px=img_width,  # ✅ 传入原始图像宽度
                            altitude_m=altitude_m,
                            sensor_width_mm=sensor_width_mm,
                            focal_length_mm=focal_length_mm
                        )
                        algae_areas.append(algae_area)
                    else:
                        algae_areas.append(0.0)
                
                print(f"  Algae areas: {[format_area_display(a, convert_to_m2) for a in algae_areas]}")

        for j, b in enumerate(box):
            draw_obj.rectangle(list(b), outline='red', width=line_width)
            
            class_id = lab[j].item()
            class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f'class_{class_id}'
            
            if calculate_algae_area and j < len(algae_areas):
                algae_area = algae_areas[j]
                if algae_area > 0:
                    area_str = format_area_display(algae_area, convert_to_m2)
                    label_text = f"{class_name} {round(scrs[j].item(), 2)} | {area_str}"
                else:
                    label_text = f"{class_name} {round(scrs[j].item(), 2)}"
            else:
                label_text = f"{class_name} {round(scrs[j].item(), 2)}"
            
            try:
                text_bbox = draw_obj.textbbox((b[0], b[1]), label_text, font=font)
                text_width = text_bbox[2] - text_bbox[0]
                text_height = text_bbox[3] - text_bbox[1]
            except:
                text_width = len(label_text) * font_size * 0.6
                text_height = font_size * 1.2
            
            background_box = [b[0], b[1] - text_height - 4, b[0] + text_width + 4, b[1]]
            draw_obj.rectangle(background_box, fill='red')
            draw_obj.text((b[0] + 2, b[1] - text_height - 2), text=label_text, fill='white', font=font)

        im.save(save_paths[i])
        print(f"Saved: {save_paths[i]} (Resolution: {img_width_display}x{img_height}, Line width: {line_width}px, Font size: {font_size}px)\n")


def draw_on_frame_fast_with_areas(frame_pil, labels, boxes, scores, algae_areas=None, convert_to_m2=False):
    """快速帧绘制（支持直接传入蓝藻面积）"""
    draw_obj = ImageDraw.Draw(frame_pil)
    
    img_width, img_height = frame_pil.size
    img_area = img_width * img_height
    base_area = 640 * 640
    line_width = max(2, int(4 * (img_area / base_area) ** 0.5))
    font_size = max(12, int(20 * (img_area / base_area) ** 0.5))
    
    try:
        from PIL import ImageFont
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except:
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except:
            font = ImageFont.load_default()
    
    for j, b in enumerate(boxes):
        draw_obj.rectangle(list(b), outline='red', width=line_width)
        
        class_id = labels[j].item()
        class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f'class_{class_id}'
        
        if algae_areas is not None and j < len(algae_areas) and algae_areas[j] > 0:
            area_str = format_area_display(algae_areas[j], convert_to_m2)
            label_text = f"{class_name} {round(scores[j].item(), 2)} | {area_str}"
        else:
            label_text = f"{class_name} {round(scores[j].item(), 2)}"
        
        try:
            text_bbox = draw_obj.textbbox((b[0], b[1]), label_text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
        except:
            text_width = len(label_text) * font_size * 0.6
            text_height = font_size * 1.2
        
        background_box = [b[0], b[1] - text_height - 4, b[0] + text_width + 4, b[1]]
        draw_obj.rectangle(background_box, fill='red')
        draw_obj.text((b[0] + 2, b[1] - text_height - 2), text=label_text, fill='white', font=font)


def process_images_batch(model, device, file_paths, size=(640, 640), output_dir='torch_results', 
                         remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8, 
                         conf_threshold=0.4, cross_class=False, prefer_larger_box=True,
                         calculate_algae_area=False, seg_max_dimension=640,
                         convert_to_m2=False, altitude_m=120, sensor_width_mm=9.6, focal_length_mm=6.7):
    """Process multiple images in batch (faster but uses more memory)"""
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
         calculate_algae_area=calculate_algae_area, orig_images_bgr=orig_images_bgr,
         seg_max_dimension=seg_max_dimension,
         convert_to_m2=convert_to_m2, altitude_m=altitude_m, 
         sensor_width_mm=sensor_width_mm, focal_length_mm=focal_length_mm)
    print(f"Batch processing complete. Results saved to '{output_dir}'")


def process_images_single(model, device, file_paths, size=(640, 640), output_dir='torch_results',
                          remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8,
                          conf_threshold=0.4, cross_class=False, prefer_larger_box=True,
                          calculate_algae_area=False, seg_max_dimension=640,
                          convert_to_m2=False, altitude_m=120, sensor_width_mm=9.6, focal_length_mm=6.7):
    """Process multiple images one by one (slower but uses less memory)"""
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
             calculate_algae_area=calculate_algae_area, 
             orig_images_bgr=[orig_img_bgr] if orig_img_bgr is not None else [None],
             seg_max_dimension=seg_max_dimension,
             convert_to_m2=convert_to_m2, altitude_m=altitude_m,
             sensor_width_mm=sensor_width_mm, focal_length_mm=focal_length_mm)
    
    print(f"\nAll images processed. Results saved to '{output_dir}'")


def process_single_image(model, device, file_path, size=(640, 640), output_path='torch_results.jpg',
                        remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8,
                        conf_threshold=0.4, cross_class=False, prefer_larger_box=True,
                        calculate_algae_area=False, seg_max_dimension=640,
                        convert_to_m2=False, altitude_m=120, sensor_width_mm=9.6, focal_length_mm=6.7):
    """Process a single image"""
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
         calculate_algae_area=calculate_algae_area,
         orig_images_bgr=[orig_img_bgr] if orig_img_bgr is not None else [None],
         seg_max_dimension=seg_max_dimension,
         convert_to_m2=convert_to_m2, altitude_m=altitude_m,
         sensor_width_mm=sensor_width_mm, focal_length_mm=focal_length_mm)
    print(f"Image processing complete. Result saved to '{output_path}'")


def process_video(model, device, file_path, size=(640, 640), output_path='torch_results.mp4',
                 remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8,
                 conf_threshold=0.4, cross_class=False, prefer_larger_box=True,
                 calculate_algae_area=False, seg_max_dimension=640,
                 convert_to_m2=False, altitude_m=120, sensor_width_mm=9.6, focal_length_mm=6.7):
    """Process video file (原始版本，逐帧推理)"""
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

    print(f"Processing video: {total_frames} frames...")
    with tqdm(total=total_frames, desc="Processing video", unit="frame") as pbar:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            w, h = frame_pil.size
            orig_size = torch.tensor([[w, h]]).to(device)
            im_data = transforms(frame_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(im_data, orig_size)
            labels, boxes, scores = output

            temp_path = 'temp_frame.jpg'
            draw([frame_pil], labels, boxes, scores, thrh=conf_threshold, save_paths=[temp_path],
                 remove_duplicates=remove_duplicates, iou_threshold=iou_threshold,
                 containment_threshold=containment_threshold, cross_class=cross_class,
                 prefer_larger_box=prefer_larger_box,
                 calculate_algae_area=calculate_algae_area,
                 orig_images_bgr=[frame] if calculate_algae_area else [None],
                 seg_max_dimension=seg_max_dimension,
                 convert_to_m2=convert_to_m2, altitude_m=altitude_m,
                 sensor_width_mm=sensor_width_mm, focal_length_mm=focal_length_mm)
            
            frame_pil = Image.open(temp_path)
            frame = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
            out.write(frame)
            pbar.update(1)

    cap.release()
    out.release()
    
    if os.path.exists('temp_frame.jpg'):
        os.remove('temp_frame.jpg')
    
    print(f"Video processing complete. Result saved to '{output_path}'")


def process_video_optimized(model, device, file_path, size=(640, 640), output_path='torch_results.mp4',
                           remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8,
                           conf_threshold=0.4, cross_class=False, prefer_larger_box=True,
                           calculate_algae_area=False,
                           skip_frames=3, scene_threshold=0.3, batch_size=4, seg_max_dimension=640,
                           temporal_smoothing=True, smoothing_alpha=0.7,
                           convert_to_m2=False, altitude_m=120, sensor_width_mm=9.6, focal_length_mm=6.7):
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
    
    # 时序平滑缓存
    smoothed_boxes = None
    smoothed_scores = None
    smoothed_labels = None
    smoothed_algae_areas = None
    
    unit_str = "m²" if convert_to_m2 else "px"
    print(f"Processing video: {total_frames} frames, {fps:.2f} FPS")
    print(f"Optimization: skip_frames={skip_frames}, scene_threshold={scene_threshold}, seg_max_dim={seg_max_dimension}")
    print(f"Temporal smoothing: {'Enabled' if temporal_smoothing else 'Disabled'} (alpha={smoothing_alpha})")
    print(f"Area unit: {unit_str}")
    if convert_to_m2:
        gsd_cm = calculate_gsd_dynamic(orig_w, altitude_m, sensor_width_mm, focal_length_mm)
        print(f"GSD = {gsd_cm:.2f} cm/px (altitude={altitude_m}m, frame_width={orig_w}px)")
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
            
            # 策略1：跳帧检测
            if frame_count % skip_frames == 1:
                should_infer = True
            
            # 策略2：场景变化检测
            if scene_threshold > 0:
                frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame_gray_resized = cv2.resize(frame_gray, (160, 90))
                
                if last_frame_gray is not None:
                    diff = cv2.absdiff(last_frame_gray, frame_gray_resized)
                    change_ratio = np.sum(diff > 30) / diff.size
                    
                    if change_ratio > scene_threshold:
                        should_infer = True
                        # 场景变化时重置平滑缓存
                        if temporal_smoothing:
                            smoothed_boxes = None
                            smoothed_scores = None
                            smoothed_labels = None
                            smoothed_algae_areas = None
                        pbar.write(f"  Scene change detected at frame {frame_count} (change={change_ratio:.2%})")
                
                last_frame_gray = frame_gray_resized
            
            # 进行推理或复用结果
            if should_infer:
                # 进行推理
                frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                im_data = transforms(frame_pil).unsqueeze(0).to(device)
                orig_size = torch.tensor([[orig_w, orig_h]]).to(device)
                
                with torch.no_grad():
                    outputs = model(im_data, orig_size)
                
                # 应用置信度阈值和去重
                scr = outputs[2][0]
                conf_mask = scr > conf_threshold
                lab = outputs[0][0][conf_mask]
                box = outputs[1][0][conf_mask]
                scrs = scr[conf_mask]
                
                if remove_duplicates and len(box) > 0:
                    box, scrs, lab = remove_duplicate_boxes(box, scrs, lab, iou_threshold,
                                                            containment_threshold, cross_class, prefer_larger_box)
                
                # 计算蓝藻面积（如果启用）
                current_algae_areas = None
                if calculate_algae_area and len(box) > 0:
                    current_algae_areas = []
                    for b in box:
                        x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
                        h, w = frame.shape[:2]
                        x1, y1 = max(0, min(x1, w)), max(0, min(y1, h))
                        x2, y2 = max(0, min(x2, w)), max(0, min(y2, h))
                        
                        crop_image = frame[y1:y2, x1:x2]
                        if crop_image.size > 0:
                            algae_area = segment_algae_in_box(
                                crop_image, 
                                max_dimension=seg_max_dimension, 
                                scale_result=True,
                                convert_to_m2=convert_to_m2,
                                original_image_width_px=orig_w,  # ✅ 传入原始帧宽度
                                altitude_m=altitude_m,
                                sensor_width_mm=sensor_width_mm,
                                focal_length_mm=focal_length_mm
                            )
                            current_algae_areas.append(algae_area)
                        else:
                            current_algae_areas.append(0.0)
                
                # 时序平滑处理
                if temporal_smoothing and smoothed_boxes is not None and len(smoothed_boxes) > 0 and len(box) > 0:
                    # 匹配当前检测框和上一帧平滑后的检测框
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
                    
                    # 应用平滑
                    new_smoothed_boxes = []
                    new_smoothed_scores = []
                    new_smoothed_labels = []
                    new_smoothed_algae_areas = []
                    for i, prev_idx in matched_indices:
                        if prev_idx >= 0:
                            smoothed_box = smoothing_alpha * box[i] + (1 - smoothing_alpha) * smoothed_boxes[prev_idx]
                            smoothed_score = smoothing_alpha * scrs[i] + (1 - smoothing_alpha) * smoothed_scores[prev_idx]
                            if current_algae_areas is not None and prev_idx < len(smoothed_algae_areas) and smoothed_algae_areas[prev_idx] is not None:
                                smoothed_area = smoothing_alpha * current_algae_areas[i] + (1 - smoothing_alpha) * smoothed_algae_areas[prev_idx]
                            elif current_algae_areas is not None:
                                smoothed_area = current_algae_areas[i]
                            elif prev_idx < len(smoothed_algae_areas):
                                smoothed_area = smoothed_algae_areas[prev_idx]
                            else:
                                smoothed_area = 0.0
                        else:
                            smoothed_box = box[i]
                            smoothed_score = scrs[i]
                            smoothed_area = current_algae_areas[i] if current_algae_areas is not None else 0.0
                        
                        new_smoothed_boxes.append(smoothed_box)
                        new_smoothed_scores.append(smoothed_score)
                        new_smoothed_labels.append(lab[i])
                        new_smoothed_algae_areas.append(smoothed_area)
                    
                    smoothed_boxes = torch.stack(new_smoothed_boxes) if new_smoothed_boxes else box
                    smoothed_scores = torch.stack(new_smoothed_scores) if new_smoothed_scores else scrs
                    smoothed_labels = torch.stack(new_smoothed_labels) if new_smoothed_labels else lab
                    smoothed_algae_areas = new_smoothed_algae_areas if new_smoothed_algae_areas else (current_algae_areas if current_algae_areas else [0.0] * len(box))
                
                else:
                    smoothed_boxes = box
                    smoothed_scores = scrs
                    smoothed_labels = lab
                    if calculate_algae_area:
                        smoothed_algae_areas = current_algae_areas if current_algae_areas is not None else [0.0] * len(box)
                    else:
                        smoothed_algae_areas = None
                
                last_results = {
                    'boxes': smoothed_boxes,
                    'scores': smoothed_scores,
                    'labels': smoothed_labels,
                    'algae_areas': smoothed_algae_areas
                }
                
                inference_count += 1
            
            # 绘制当前帧
            if last_results is not None and len(last_results['boxes']) > 0:
                frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                draw_on_frame_fast_with_areas(
                    frame_pil, 
                    last_results['labels'], 
                    last_results['boxes'], 
                    last_results['scores'],
                    last_results['algae_areas'],
                    convert_to_m2=convert_to_m2
                )
                frame_out = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
                out.write(frame_out)
                written_frames += 1
            else:
                out.write(frame)
                written_frames += 1
            
            # 更新进度条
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
    print(f"Video processing complete!")
    print(f"Input frames: {frame_count}")
    print(f"Output frames: {written_frames}")
    print(f"Inferences: {inference_count}")
    print(f"Actual speedup: {speedup:.1f}x")
    print(f"Frame match: {'✓ OK' if written_frames == frame_count else '✗ MISMATCH'}")
    print(f"Result saved to: {output_path}")
    print(f"{'='*60}")


def get_image_files(directory):
    """Get all image files from a directory"""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    image_files = []
    
    for file in os.listdir(directory):
        if os.path.splitext(file)[1].lower() in image_extensions:
            image_files.append(os.path.join(directory, file))
    
    return sorted(image_files)


def main(args):
    """Main function"""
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
    
    if os.path.isdir(input_path):
        file_paths = get_image_files(input_path)
        
        if not file_paths:
            print(f"No images found in directory: {input_path}")
            return
        
        print(f"Found {len(file_paths)} images in directory: {input_path}")
        
        if args.batch_size > 1 and len(file_paths) > 1:
            for i in range(0, len(file_paths), args.batch_size):
                batch = file_paths[i:i+args.batch_size]
                print(f"\n{'='*60}")
                print(f"Processing batch {i//args.batch_size + 1} ({len(batch)} images)")
                print(f"{'='*60}")
                process_images_batch(model, device, batch, img_size, args.output,
                                   remove_duplicates=args.remove_duplicates,
                                   iou_threshold=args.iou_threshold,
                                   containment_threshold=args.containment_threshold,
                                   conf_threshold=args.conf_threshold,
                                   cross_class=args.cross_class,
                                   prefer_larger_box=args.prefer_larger_box,
                                   calculate_algae_area=args.calculate_algae_area,
                                   seg_max_dimension=args.seg_max_dimension,
                                   convert_to_m2=args.convert_to_m2,
                                   altitude_m=args.altitude,
                                   sensor_width_mm=args.sensor_width,
                                   focal_length_mm=args.focal_length)
        else:
            process_images_single(model, device, file_paths, img_size, args.output,
                                remove_duplicates=args.remove_duplicates,
                                iou_threshold=args.iou_threshold,
                                containment_threshold=args.containment_threshold,
                                conf_threshold=args.conf_threshold,
                                cross_class=args.cross_class,
                                prefer_larger_box=args.prefer_larger_box,
                                calculate_algae_area=args.calculate_algae_area,
                                seg_max_dimension=args.seg_max_dimension,
                                convert_to_m2=args.convert_to_m2,
                                altitude_m=args.altitude,
                                sensor_width_mm=args.sensor_width,
                                focal_length_mm=args.focal_length)
    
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
                               calculate_algae_area=args.calculate_algae_area,
                               seg_max_dimension=args.seg_max_dimension,
                               convert_to_m2=args.convert_to_m2,
                               altitude_m=args.altitude,
                               sensor_width_mm=args.sensor_width,
                               focal_length_mm=args.focal_length)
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
                                  calculate_algae_area=args.calculate_algae_area,
                                  skip_frames=args.skip_frames,
                                  scene_threshold=args.scene_threshold,
                                  batch_size=args.video_batch_size,
                                  seg_max_dimension=args.seg_max_dimension,
                                  temporal_smoothing=args.temporal_smoothing,
                                  smoothing_alpha=args.smoothing_alpha,
                                  convert_to_m2=args.convert_to_m2,
                                  altitude_m=args.altitude,
                                  sensor_width_mm=args.sensor_width,
                                  focal_length_mm=args.focal_length)
    
    else:
        print(f"Error: Invalid input path: {input_path}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='DEIMv2 Inference Tool with Dynamic GSD Calculation (m²) - FIXED VERSION',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 图片推理（使用默认参数：Matrice 3TD @ 120m）
  python torch_inf_optim1_area1.py -c config.yml -r model.pth -i test.jpg \\
      --calculate_algae_area --convert_to_m2
  
  # 图片推理（自定义飞行高度）
  python torch_inf_optim1_area1.py -c config.yml -r model.pth -i test.jpg \\
      --calculate_algae_area --convert_to_m2 --altitude 150
  
  # 批量图片处理
  python torch_inf_optim1_area1.py -c config.yml -r model.pth -i image_folder/ \\
      --calculate_algae_area --convert_to_m2 -b 4
  
  # 视频推理（带时序平滑）
  python torch_inf_optim1_area1.py -c config.yml -r model.pth -i video.mp4 \\
      --calculate_algae_area --convert_to_m2 --temporal_smoothing
  
  # 视频推理（自定义所有参数）
  python torch_inf_optim1_area1.py -c config.yml -r model.pth -i video.mp4 \\
      --calculate_algae_area --convert_to_m2 \\
      --altitude 100 --sensor_width 9.6 --focal_length 6.7 \\
      --skip_frames 3 --temporal_smoothing
  
  # 🆕 只显示像素面积（不转换为平方米）
  python torch_inf_optim1_area1.py -c config.yml -r model.pth -i test.jpg \\
      --calculate_algae_area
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
    parser.add_argument('--no_remove_duplicates', dest='remove_duplicates', action='store_false',
                        help='Disable duplicate removal (enabled by default)')
    parser.add_argument('--iou_threshold', type=float, default=0.5, 
                        help='IoU threshold for duplicate removal (default: 0.5)')
    parser.add_argument('--containment_threshold', type=float, default=0.8, 
                        help='Containment threshold (default: 0.8 = 80%%)')
    parser.add_argument('--cross_class', action='store_true',
                        help='Enable cross-class duplicate removal')
    parser.add_argument('--no_prefer_larger_box', dest='prefer_larger_box', action='store_false',
                        help='Disable preferring larger boxes (default: enabled)')
    
    # 🆕 面积计算参数
    parser.add_argument('--calculate_algae_area', action='store_true',
                        help='Calculate algae area for each detection box (default: disabled)')
    parser.add_argument('--seg_max_dimension', type=int, default=640,
                        help='Max dimension for segmentation downsampling (default: 640, set 0 to disable)')
    parser.add_argument('--convert_to_m2', action='store_true',
                        help='Convert area to square meters (default: disabled, output in pixels)')
    
    # 🆕 相机参数（用于动态计算 GSD）
    parser.add_argument('--altitude', type=float, default=120,
                        help='Flight altitude in meters (default: 120)')
    parser.add_argument('--sensor_width', type=float, default=9.6,
                        help='Camera sensor width in mm (default: 9.6 for Matrice 3TD)')
    parser.add_argument('--focal_length', type=float, default=6.7,
                        help='Lens focal length in mm (default: 6.7 for Matrice 3TD)')
    
    # 视频优化参数
    parser.add_argument('--skip_frames', type=int, default=3,
                        help='Process every N frames for video (default: 3)')
    parser.add_argument('--scene_threshold', type=float, default=0.3,
                        help='Scene change threshold for key frame detection (default: 0.3)')
    parser.add_argument('--video_batch_size', type=int, default=4,
                        help='Batch size for video frame processing (default: 4)')
    parser.add_argument('--temporal_smoothing', action='store_true',
                        help='Enable temporal smoothing for video (default: disabled)')
    parser.add_argument('--smoothing_alpha', type=float, default=0.7,
                        help='Smoothing factor (0-1, higher=more responsive, default: 0.7)')
    
    parser.set_defaults(
        remove_duplicates=True, 
        prefer_larger_box=True, 
        calculate_algae_area=False, 
        temporal_smoothing=False,
        convert_to_m2=False
    )
    
    args = parser.parse_args()
    
    # 🆕 显示配置信息
    print("\n" + "="*70)
    print("DEIMv2 Inference Configuration (Dynamic GSD - FIXED VERSION)")
    print("="*70)
    print(f"Config: {args.config}")
    print(f"Checkpoint: {args.resume}")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Device: {args.device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Confidence threshold: {args.conf_threshold}")
    
    print(f"\nAlgae area calculation: {'Enabled' if args.calculate_algae_area else 'Disabled'}")
    if args.calculate_algae_area:
        print(f"  Segmentation max dimension: {args.seg_max_dimension if args.seg_max_dimension > 0 else 'Disabled (no downsampling)'}")
        print(f"  Unit: {'Square meters (m²)' if args.convert_to_m2 else 'Pixels (px)'}")
        
        if args.convert_to_m2:
            print(f"\n  🔧 Camera parameters (for GSD calculation):")
            print(f"    Altitude: {args.altitude} m")
            print(f"    Sensor width: {args.sensor_width} mm")
            print(f"    Focal length: {args.focal_length} mm")
            
            # 🆕 显示理论 GSD（假设不同分辨率）
            example_width_list = [14400, 8064, 6048, 4032, 3840, 1920]
            print(f"\n  📊 Estimated GSD at different resolutions:")
            for width in example_width_list:
                gsd = calculate_gsd_dynamic(width, args.altitude, args.sensor_width, args.focal_length)
                ground_width = (args.altitude / (args.focal_length / 1000)) * (args.sensor_width / 1000)
                print(f"    @ {width:5d}px width: GSD = {gsd:5.2f} cm/px  (Ground width: {ground_width:6.1f} m)")
            
            print(f"\n  ⚠️  Note: GSD is calculated using ORIGINAL image width")
            print(f"           (not crop box width, not downsampled size)")
    
    print(f"\nDuplicate removal: {'Enabled' if args.remove_duplicates else 'Disabled'}")
    if args.remove_duplicates:
        print(f"  IoU threshold: {args.iou_threshold}")
        print(f"  Containment threshold: {args.containment_threshold} ({args.containment_threshold*100:.0f}%)")
        print(f"  Cross-class NMS: {'Enabled' if args.cross_class else 'Disabled'}")
        print(f"  Prefer larger box: {'Enabled' if args.prefer_larger_box else 'Disabled'}")
    
    # 检测是否为视频文件
    is_video = False
    if os.path.isfile(args.input):
        ext = os.path.splitext(args.input)[1].lower()
        if ext not in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']:
            is_video = True
    
    if is_video:
        print(f"\nVideo optimization:")
        print(f"  Skip frames: {args.skip_frames}")
        print(f"  Scene threshold: {args.scene_threshold}")
        print(f"  Video batch size: {args.video_batch_size}")
        print(f"  Temporal smoothing: {'Enabled' if args.temporal_smoothing else 'Disabled'}")
        if args.temporal_smoothing:
            print(f"  Smoothing alpha: {args.smoothing_alpha}")
    
    print("="*70 + "\n")
    
    main(args)
