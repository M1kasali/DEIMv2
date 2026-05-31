"""
DEIMv2: Real-Time Object Detection Meets DINOv3
Copyright (c) 2025 The DEIMv2 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Batch inference version with Enhanced NMS (IoU + Containment + Size Preference) + Algae Area Segmentation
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

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from engine.core import YAMLConfig

# ============================================================================
# 类别名称定义（按ID顺序：0, 1, 2, 3, 4, 5）
# ============================================================================
CLASS_NAMES = ['algae', 'bga_particulate', 'bga_streaks', 'bga_scum', 'bga_yellow', 'bga_white']
# ============================================================================


def segment_algae_in_box(crop_image,
                         h_lower=25, h_upper=95,
                         s_thresh=55, v_thresh=45,
                         adaptive_blocks=[51, 101, 151, 201, 301, 401, 501, 601],
                         adaptive_C=-5,
                         min_area_keep=100):
    """
    在裁剪的检测框内进行蓝藻分割，返回蓝藻像素数量
    
    Args:
        crop_image: BGR格式的numpy数组，检测框内的图像
        其他参数：与 seg_algae.stage1.py 相同
    
    Returns:
        algae_pixel_count: 蓝藻像素数量
    """
    if crop_image is None or crop_image.size == 0:
        return 0
    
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
    
    # 过滤掉过大的block_size（必须小于图像尺寸且为奇数）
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
        return 0
    
    # 取所有尺度的并集
    final_mask = adaptive_results[0]
    for mask in adaptive_results[1:]:
        final_mask = cv2.bitwise_or(final_mask, mask)

    # 必须同时满足：自适应 & s & v & hue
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
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(final_mask, connectivity=8)
    filtered_mask = np.zeros_like(final_mask)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area_keep:
            filtered_mask[labels == i] = 255
    final_mask = filtered_mask

    # --- 6. 最后平滑 ---
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel_medium, iterations=1)

    # --- 7. 统计蓝藻像素数量 ---
    algae_pixel_count = np.sum(final_mask == 255)
    
    return algae_pixel_count


def compute_iou(box1, box2):
    """Compute IoU between two boxes [x1, y1, x2, y2]
    
    Args:
        box1: Tensor or list [x1, y1, x2, y2]
        box2: Tensor or list [x1, y1, x2, y2]
    
    Returns:
        IoU value between 0 and 1
    """
    # Convert to tensor if needed
    if not isinstance(box1, torch.Tensor):
        box1 = torch.tensor(box1)
    if not isinstance(box2, torch.Tensor):
        box2 = torch.tensor(box2)
    
    # Compute intersection
    x1 = torch.max(box1[0], box2[0])
    y1 = torch.max(box1[1], box2[1])
    x2 = torch.min(box1[2], box2[2])
    y2 = torch.min(box1[3], box2[3])
    
    inter_area = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    
    # Compute union
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    
    # Compute IoU
    iou = inter_area / union_area if union_area > 0 else torch.tensor(0.0)
    
    return iou.item()


def compute_containment(box1, box2):
    """计算box2被box1包含的程度
    
    Args:
        box1: Tensor or list [x1, y1, x2, y2] - 可能是大框
        box2: Tensor or list [x1, y1, x2, y2] - 可能是小框
    
    Returns:
        containment: box2在box1中的比例 (0-1)
        例如：返回0.8表示box2有80%的面积在box1内
    """
    # Convert to tensor if needed
    if not isinstance(box1, torch.Tensor):
        box1 = torch.tensor(box1)
    if not isinstance(box2, torch.Tensor):
        box2 = torch.tensor(box2)
    
    # 计算交集
    x1 = torch.max(box1[0], box2[0])
    y1 = torch.max(box1[1], box2[1])
    x2 = torch.min(box1[2], box2[2])
    y2 = torch.min(box1[3], box2[3])
    
    inter_area = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    
    # box2的面积
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    # 包含度 = 交集 / box2面积
    containment = inter_area / box2_area if box2_area > 0 else torch.tensor(0.0)
    
    return containment.item()


def remove_duplicate_boxes(boxes, scores, labels, iou_threshold=0.5, containment_threshold=0.8, 
                          cross_class=False, prefer_larger_box=True):
    """Remove duplicate boxes based on IoU and containment (Enhanced NMS for DETR)
    
    这个函数实现了增强版NMS：
    1. 按置信度从高到低排序
    2. 保留高置信度的框
    3. 移除满足以下任一条件的低置信度框：
       - IoU > iou_threshold（标准NMS条件）
       - 包含度 > containment_threshold（大框包小框）
    4. 当小框被大框包含时，可选择保留大框（prefer_larger_box=True）
    
    Args:
        boxes: [N, 4] tensor of boxes in [x1, y1, x2, y2] format
        scores: [N] tensor of confidence scores
        labels: [N] tensor of class labels
        iou_threshold: IoU threshold for considering boxes as duplicates (default: 0.5)
        containment_threshold: Containment threshold, e.g., 0.8 means 80% contained (default: 0.8)
        cross_class: If True, remove duplicates across different classes
        prefer_larger_box: If True, when a small box is contained in a large box, keep the large box
    
    Returns:
        Filtered boxes, scores, labels
    """
    if len(boxes) == 0:
        return boxes, scores, labels
    
    # Sort by score (descending) - 高置信度优先
    sorted_indices = torch.argsort(scores, descending=True)
    boxes = boxes[sorted_indices]
    scores = scores[sorted_indices]
    labels = labels[sorted_indices]
    
    keep_mask = torch.ones(len(boxes), dtype=torch.bool)
    
    # Iterate through all boxes
    for i in range(len(boxes)):
        if not keep_mask[i]:
            continue
        
        for j in range(i + 1, len(boxes)):
            if not keep_mask[j]:
                continue
            
            # 如果不启用跨类别，只比较同类别的框
            if not cross_class and labels[i] != labels[j]:
                continue
            
            # 计算IoU
            iou = compute_iou(boxes[i], boxes[j])
            
            # 计算双向包含度
            containment_j_in_i = compute_containment(boxes[i], boxes[j])  # j被i包含
            containment_i_in_j = compute_containment(boxes[j], boxes[i])  # i被j包含
            
            # 计算面积
            area_i = (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1])
            area_j = (boxes[j][2] - boxes[j][0]) * (boxes[j][3] - boxes[j][1])
            
            should_remove = False
            remove_target = None  # 记录要移除哪个框
            
            # 条件1：标准IoU过滤（移除低置信度的框j）
            if iou > iou_threshold:
                should_remove = True
                remove_target = j
            
            # 条件2：包含度过滤
            elif containment_j_in_i > containment_threshold or containment_i_in_j > containment_threshold:
                should_remove = True
                
                # 情况A：j被i包含（j是小框，i是大框）
                if containment_j_in_i > containment_threshold:
                    if prefer_larger_box and area_i > area_j:
                        # 保留大框i，移除小框j
                        remove_target = j
                    else:
                        # 保留高置信度的框j，移除i
                        remove_target = j
                
                # 情况B：i被j包含（i是小框，j是大框）
                elif containment_i_in_j > containment_threshold:
                    if prefer_larger_box and area_j > area_i:
                        # i是小框但置信度高，j是大框但置信度低
                        # 保留大框j，移除小框i
                        remove_target = i
                    else:
                        # 保留高置信度的框i，移除j
                        remove_target = j
            
            if should_remove and remove_target is not None:
                keep_mask[remove_target] = False
    
    return boxes[keep_mask], scores[keep_mask], labels[keep_mask]


def draw(images, labels, boxes, scores, thrh=0.4, save_paths=None, 
         remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8, 
         cross_class=False, prefer_larger_box=True, 
         calculate_algae_area=False, orig_images_bgr=None):
    """Draw bounding boxes on images with adaptive line width and font size
    
    Args:
        images: List of PIL images
        labels: Predicted labels for each image
        boxes: Predicted boxes for each image
        scores: Predicted scores for each image
        thrh: Confidence threshold
        save_paths: List of output paths for each image
        remove_duplicates: Whether to apply NMS-like duplicate removal
        iou_threshold: IoU threshold for duplicate removal (default: 0.5)
        containment_threshold: Containment threshold for removing contained boxes (default: 0.8)
        cross_class: Whether to remove duplicates across different classes
        prefer_larger_box: Whether to prefer larger boxes when small box is contained in large box
        calculate_algae_area: Whether to calculate algae area for each box (NEW)
        orig_images_bgr: List of original BGR images for algae segmentation (NEW)
    """
    if save_paths is None:
        save_paths = [f'torch_results_{i}.jpg' for i in range(len(images))]
    
    for i, im in enumerate(images):
        draw_obj = ImageDraw.Draw(im)
        
        # Calculate adaptive line width and font size based on image resolution
        img_width, img_height = im.size
        img_area = img_width * img_height
        
        # Adaptive line width
        base_area = 640 * 640
        line_width = max(2, int(4 * (img_area / base_area) ** 0.5))
        
        # Adaptive font size
        font_size = max(12, int(20 * (img_area / base_area) ** 0.5))
        try:
            from PIL import ImageFont
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        except:
            try:
                font = ImageFont.truetype("arial.ttf", font_size)
            except:
                font = ImageFont.load_default()
        
        # Step 1: Filter by confidence threshold
        scr = scores[i]
        conf_mask = scr > thrh
        lab = labels[i][conf_mask]
        box = boxes[i][conf_mask]
        scrs = scr[conf_mask]
        
        num_boxes_before = len(box)
        print(f"Image {i}: {num_boxes_before} boxes after confidence threshold {thrh}")
        
        # Step 2: Remove duplicates (Enhanced NMS with IoU + Containment + Size Preference)
        if remove_duplicates and len(box) > 0:
            box, scrs, lab = remove_duplicate_boxes(box, scrs, lab, iou_threshold, 
                                                    containment_threshold, cross_class, prefer_larger_box)
            num_boxes_after = len(box)
            nms_type = "cross-class" if cross_class else "per-class"
            size_pref = "prefer-larger" if prefer_larger_box else "prefer-higher-conf"
            print(f"Image {i}: {num_boxes_after} boxes after {nms_type} duplicate removal ({size_pref})")
            print(f"  (IoU threshold={iou_threshold}, Containment threshold={containment_threshold})")
            print(f"  Removed {num_boxes_before - num_boxes_after} boxes")

        # Step 3: Calculate algae area for each box (NEW)
        algae_areas = []
        if calculate_algae_area and orig_images_bgr is not None and i < len(orig_images_bgr):
            orig_img_bgr = orig_images_bgr[i]
            if orig_img_bgr is not None:
                print(f"  Calculating algae areas for {len(box)} boxes...")
                
                for box_idx, b in enumerate(box):
                    x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
                    
                    # 确保坐标在图像范围内
                    h, w = orig_img_bgr.shape[:2]
                    x1 = max(0, min(x1, w))
                    y1 = max(0, min(y1, h))
                    x2 = max(0, min(x2, w))
                    y2 = max(0, min(y2, h))
                    
                    # 裁剪检测框内的图像
                    crop_image = orig_img_bgr[y1:y2, x1:x2]
                    
                    # 计算蓝藻面积
                    if crop_image.size > 0:
                        algae_area = segment_algae_in_box(crop_image)
                        algae_areas.append(algae_area)
                    else:
                        algae_areas.append(0)
                
                print(f"  Algae areas: {algae_areas}")

        # Step 4: Draw boxes
        for j, b in enumerate(box):
            # Draw bounding box
            draw_obj.rectangle(list(b), outline='red', width=line_width)
            
            # 获取类别名称
            class_id = lab[j].item()
            class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f'class_{class_id}'
            
            # 构建标签文本 (NEW: 添加面积信息)
            if calculate_algae_area and j < len(algae_areas):
                algae_area = algae_areas[j]
                if algae_area > 0:
                    label_text = f"{class_name} {round(scrs[j].item(), 2)} | {algae_area}px"
                else:
                    label_text = f"{class_name} {round(scrs[j].item(), 2)}"
            else:
                label_text = f"{class_name} {round(scrs[j].item(), 2)}"
            
            # Calculate text background position
            try:
                text_bbox = draw_obj.textbbox((b[0], b[1]), label_text, font=font)
                text_width = text_bbox[2] - text_bbox[0]
                text_height = text_bbox[3] - text_bbox[1]
            except:
                text_width = len(label_text) * font_size * 0.6
                text_height = font_size * 1.2
            
            # Draw text background for better visibility
            background_box = [
                b[0], 
                b[1] - text_height - 4,
                b[0] + text_width + 4,
                b[1]
            ]
            draw_obj.rectangle(background_box, fill='red')
            
            # Draw text
            draw_obj.text((b[0] + 2, b[1] - text_height - 2), 
                         text=label_text, 
                         fill='white',
                         font=font)

        im.save(save_paths[i])
        print(f"Saved: {save_paths[i]} (Resolution: {img_width}x{img_height}, Line width: {line_width}px, Font size: {font_size}px)\n")


def process_images_batch(model, device, file_paths, size=(640, 640), output_dir='torch_results', 
                         remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8, 
                         conf_threshold=0.4, cross_class=False, prefer_larger_box=True,
                         calculate_algae_area=False):
    """Process multiple images in batch (faster but uses more memory)"""
    os.makedirs(output_dir, exist_ok=True)
    
    images_pil = []
    orig_images_bgr = []  # NEW
    orig_sizes = []
    output_paths = []
    
    # Load all images
    print(f"Loading {len(file_paths)} images...")
    for file_path in file_paths:
        # NEW: 读取原始BGR图像用于蓝藻分割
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
        
        # Generate output path
        filename = os.path.basename(file_path)
        name, ext = os.path.splitext(filename)
        output_path = os.path.join(output_dir, f"{name}_result{ext}")
        output_paths.append(output_path)
    
    # Transform images
    transforms = T.Compose([
        T.Resize(size),
        T.ToTensor(),
    ])
    
    im_data_list = [transforms(im).unsqueeze(0) for im in images_pil]
    im_data = torch.cat(im_data_list, dim=0).to(device)
    orig_sizes_tensor = torch.tensor(orig_sizes).to(device)
    
    # Inference
    print(f"Running inference on batch of {len(file_paths)} images...")
    with torch.no_grad():
        output = model(im_data, orig_sizes_tensor)
    labels, boxes, scores = output
    
    # Draw and save results (NEW: 传递原始BGR图像)
    draw(images_pil, labels, boxes, scores, thrh=conf_threshold, save_paths=output_paths, 
         remove_duplicates=remove_duplicates, iou_threshold=iou_threshold, 
         containment_threshold=containment_threshold, cross_class=cross_class,
         prefer_larger_box=prefer_larger_box, 
         calculate_algae_area=calculate_algae_area, orig_images_bgr=orig_images_bgr)
    print(f"Batch processing complete. Results saved to '{output_dir}'")


def process_images_single(model, device, file_paths, size=(640, 640), output_dir='torch_results',
                          remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8,
                          conf_threshold=0.4, cross_class=False, prefer_larger_box=True,
                          calculate_algae_area=False):
    """Process multiple images one by one (slower but uses less memory)"""
    os.makedirs(output_dir, exist_ok=True)
    
    transforms = T.Compose([
        T.Resize(size),
        T.ToTensor(),
    ])
    
    for idx, file_path in enumerate(file_paths):
        print(f"\nProcessing [{idx+1}/{len(file_paths)}]: {os.path.basename(file_path)}")
        
        # NEW: 读取原始BGR图像用于蓝藻分割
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
        
        # Generate output path
        filename = os.path.basename(file_path)
        name, ext = os.path.splitext(filename)
        output_path = os.path.join(output_dir, f"{name}_result{ext}")
        
        # NEW: 传递原始BGR图像
        draw([im_pil], labels, boxes, scores, thrh=conf_threshold, save_paths=[output_path],
             remove_duplicates=remove_duplicates, iou_threshold=iou_threshold,
             containment_threshold=containment_threshold, cross_class=cross_class,
             prefer_larger_box=prefer_larger_box,
             calculate_algae_area=calculate_algae_area, 
             orig_images_bgr=[orig_img_bgr] if orig_img_bgr is not None else [None])
    
    print(f"\nAll images processed. Results saved to '{output_dir}'")


def process_single_image(model, device, file_path, size=(640, 640), output_path='torch_results.jpg',
                        remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8,
                        conf_threshold=0.4, cross_class=False, prefer_larger_box=True,
                        calculate_algae_area=False):
    """Process a single image"""
    # NEW: 读取原始BGR图像用于蓝藻分割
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
    
    # NEW: 传递原始BGR图像
    draw([im_pil], labels, boxes, scores, thrh=conf_threshold, save_paths=[output_path],
         remove_duplicates=remove_duplicates, iou_threshold=iou_threshold,
         containment_threshold=containment_threshold, cross_class=cross_class,
         prefer_larger_box=prefer_larger_box,
         calculate_algae_area=calculate_algae_area,
         orig_images_bgr=[orig_img_bgr] if orig_img_bgr is not None else [None])
    print(f"Image processing complete. Result saved to '{output_path}'")


def process_video(model, device, file_path, size=(640, 640), output_path='torch_results.mp4',
                 remove_duplicates=True, iou_threshold=0.5, containment_threshold=0.8,
                 conf_threshold=0.4, cross_class=False, prefer_larger_box=True,
                 calculate_algae_area=False):
    """Process video file"""
    cap = cv2.VideoCapture(file_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    out = cv2.VideoWriter(output_path, fourcc, fps, (orig_w, orig_h))

    transforms = T.Compose([
        T.Resize(size),
        T.ToTensor(),
    ])

    frame_count = 0
    print("Processing video frames...")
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
        
        # NEW: 传递原始BGR帧
        draw([frame_pil], labels, boxes, scores, thrh=conf_threshold, save_paths=[temp_path],
             remove_duplicates=remove_duplicates, iou_threshold=iou_threshold,
             containment_threshold=containment_threshold, cross_class=cross_class,
             prefer_larger_box=prefer_larger_box,
             calculate_algae_area=calculate_algae_area,
             orig_images_bgr=[frame] if calculate_algae_area else [None])
        
        frame_pil = Image.open(temp_path)
        frame = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
        out.write(frame)
        frame_count += 1

        if frame_count % 10 == 0:
            print(f"Processed {frame_count} frames...")

    cap.release()
    out.release()
    
    if os.path.exists('temp_frame.jpg'):
        os.remove('temp_frame.jpg')
    
    print(f"Video processing complete. Result saved to '{output_path}'")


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

    # 打印类别名称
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
                                   calculate_algae_area=args.calculate_algae_area)
        else:
            process_images_single(model, device, file_paths, img_size, args.output,
                                remove_duplicates=args.remove_duplicates,
                                iou_threshold=args.iou_threshold,
                                containment_threshold=args.containment_threshold,
                                conf_threshold=args.conf_threshold,
                                cross_class=args.cross_class,
                                prefer_larger_box=args.prefer_larger_box,
                                calculate_algae_area=args.calculate_algae_area)
    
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
                               calculate_algae_area=args.calculate_algae_area)
        else:
            output_filename = f"{os.path.splitext(os.path.basename(input_path))[0]}_result.mp4"
            output_path = os.path.join(args.output, output_filename)
            process_video(model, device, input_path, img_size, output_path,
                        remove_duplicates=args.remove_duplicates,
                        iou_threshold=args.iou_threshold,
                        containment_threshold=args.containment_threshold,
                        conf_threshold=args.conf_threshold,
                        cross_class=args.cross_class,
                        prefer_larger_box=args.prefer_larger_box,
                        calculate_algae_area=args.calculate_algae_area)
    
    else:
        print(f"Error: Invalid input path: {input_path}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='DEIMv2 Batch Inference Tool with Enhanced NMS + Algae Area Segmentation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic inference (no algae area calculation)
  python torch_inf_optim1_area.py -c config.yml -r model.pth -i test.jpg
  
  # With algae area calculation
  python torch_inf_optim1_area.py -c config.yml -r model.pth -i test.jpg --calculate_algae_area
  
  # Aggressive containment filtering + algae area
  python torch_inf_optim1_area.py -c config.yml -r model.pth -i test.jpg \\
      --containment_threshold 0.5 --calculate_algae_area
  
  # Cross-class NMS + algae area
  python torch_inf_optim1_area.py -c config.yml -r model.pth -i test.jpg \\
      --cross_class --prefer_larger_box --calculate_algae_area
  
  # Batch processing with algae area
  python torch_inf_optim1_area.py -c config.yml -r model.pth -i /path/to/images/ \\
      -b 4 --calculate_algae_area
        """
    )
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
    parser.add_argument('--conf_threshold', type=float, default=0.4, 
                        help='Confidence threshold for visualization (default: 0.4)')
    parser.add_argument('--no_remove_duplicates', dest='remove_duplicates', action='store_false',
                        help='Disable duplicate removal (enabled by default)')
    parser.add_argument('--iou_threshold', type=float, default=0.5, 
                        help='IoU threshold for duplicate removal (default: 0.5)')
    parser.add_argument('--containment_threshold', type=float, default=0.8, 
                        help='Containment threshold: remove boxes if X%% contained in another box (default: 0.8 = 80%%)')
    parser.add_argument('--cross_class', action='store_true',
                        help='Enable cross-class duplicate removal (remove overlapping boxes even if different classes)')
    parser.add_argument('--no_prefer_larger_box', dest='prefer_larger_box', action='store_false',
                        help='Disable preferring larger boxes when small box is contained in large box (default: enabled)')
    parser.add_argument('--calculate_algae_area', action='store_true',
                        help='Calculate algae area for each detection box (default: disabled)')
    parser.set_defaults(remove_duplicates=True, prefer_larger_box=True, calculate_algae_area=False)
    
    args = parser.parse_args()
    
    # Print configuration
    print("\n" + "="*70)
    print("DEIMv2 Inference Configuration (Enhanced NMS + Algae Area)")
    print("="*70)
    print(f"Config: {args.config}")
    print(f"Checkpoint: {args.resume}")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Device: {args.device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Confidence threshold: {args.conf_threshold}")
    print(f"Algae area calculation: {'Enabled' if args.calculate_algae_area else 'Disabled'}")
    print(f"Duplicate removal: {'Enabled' if args.remove_duplicates else 'Disabled'}")
    if args.remove_duplicates:
        print(f"  IoU threshold: {args.iou_threshold}")
        print(f"  Containment threshold: {args.containment_threshold} ({args.containment_threshold*100:.0f}%)")
        print(f"  Cross-class NMS: {'Enabled' if args.cross_class else 'Disabled (same class only)'}")
        print(f"  Prefer larger box: {'Enabled (keep large box when small box contained)' if args.prefer_larger_box else 'Disabled (keep high confidence)'}")
    print("="*70 + "\n")
    
    main(args)