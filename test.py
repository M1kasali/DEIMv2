"""
DEIMv2 业务级自动评测脚本 (终极完美修复版)
包含：业务对账 (双向包含) + 达标率统计 + 蓝藻占比(Mask) + 智能分拣 + GT对比可视化 + 边界防崩保护
"""

import os
import sys
import json
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from engine.core import YAMLConfig

CLASS_NAMES = ['algae', 'bga_particulate', 'bga_streaks', 'bga_scum', 'bga_yellow', 'bga_white']

# ==========================================
# 1. 业务对账核心模块
# ==========================================
def load_gt_json(json_path):
    print(f"正在加载真实标签 JSON: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    id_to_name = {img['id']: img['file_name'] for img in data['images']}
    gt_dict = {name: [] for name in id_to_name.values()}
    
    for ann in data.get('annotations', []):
        img_name = id_to_name.get(ann['image_id'])
        if img_name:
            # COCO bbox 是 [x, y, w, h]，转成 [x1, y1, x2, y2]
            x, y, w, h = ann['bbox']
            gt_dict[img_name].append([x, y, x+w, y+h])
    
    print(f"成功加载 {len(gt_dict)} 张图片的真实标签！")
    return gt_dict

def check_any_overlap(pred_boxes, gt_boxes, iou_threshold=0.3):
    """
    检查预测框与真实框是否有实质性重合 (终极护盾版)
    结合了 IoU、红包绿(contain_gt)、绿包红(contain_pred) 三重判定。
    """
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return False
        
    for p_box in pred_boxes:
        for g_box in gt_boxes:
            # 1. 传统的交并比
            iou = compute_iou(p_box, g_box)
            
            # 2. 真实框被包围的比例 (IoG) - 应对"红框极大，绿框极小"
            contain_gt = compute_containment(p_box, g_box) 
            
            # 3. 预测框落在真实区域内的比例 - 应对"绿框极大，红框极小"
            contain_pred = compute_containment(g_box, p_box) 
            
            # 只要满足这三条中的任意一条，即视为发现成功
            if iou >= iou_threshold or contain_gt >= iou_threshold or contain_pred >= iou_threshold:
                return True
    return False

# ==========================================
# 2. 几何与 NMS 工具模块
# ==========================================
def compute_iou(box1, box2):
    if not isinstance(box1, torch.Tensor): box1 = torch.tensor(box1)
    if not isinstance(box2, torch.Tensor): box2 = torch.tensor(box2)
    x1, y1 = torch.max(box1[0], box2[0]), torch.max(box1[1], box2[1])
    x2, y2 = torch.min(box1[2], box2[2]), torch.min(box1[3], box2[3])
    inter_area = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    union_area = (box1[2] - box1[0]) * (box1[3] - box1[1]) + (box2[2] - box2[0]) * (box2[3] - box2[1]) - inter_area
    return (inter_area / union_area).item() if union_area > 0 else 0.0

def compute_containment(box_outer, box_inner):
    """计算 box_inner 有多少面积被包含在了 box_outer 里面"""
    if not isinstance(box_outer, torch.Tensor): box_outer = torch.tensor(box_outer)
    if not isinstance(box_inner, torch.Tensor): box_inner = torch.tensor(box_inner)
    x1, y1 = torch.max(box_outer[0], box_inner[0]), torch.max(box_outer[1], box_inner[1])
    x2, y2 = torch.min(box_outer[2], box_inner[2]), torch.min(box_outer[3], box_inner[3])
    inter_area = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    inner_area = (box_inner[2] - box_inner[0]) * (box_inner[3] - box_inner[1])
    return (inter_area / inner_area).item() if inner_area > 0 else 0.0

def remove_duplicate_boxes(boxes, scores, labels, iou_threshold=0.5, containment_threshold=0.8):
    if len(boxes) == 0: return boxes, scores, labels
    sorted_indices = torch.argsort(scores, descending=True)
    boxes, scores, labels = boxes[sorted_indices], scores[sorted_indices], labels[sorted_indices]
    keep_mask = torch.ones(len(boxes), dtype=torch.bool)
    for i in range(len(boxes)):
        if not keep_mask[i]: continue
        for j in range(i + 1, len(boxes)):
            if not keep_mask[j] or labels[i] != labels[j]: continue
            if compute_iou(boxes[i], boxes[j]) > iou_threshold or compute_containment(boxes[i], boxes[j]) > containment_threshold or compute_containment(boxes[j], boxes[i]) > containment_threshold:
                keep_mask[j] = False
    return boxes[keep_mask], scores[keep_mask], labels[keep_mask]

def get_text_size(draw_obj, text, font):
    try:
        bbox = draw_obj.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]
    except: return len(text) * 10, 15

# ==========================================
# 3. 蓝藻 Mask 分割与占比计算模块
# ==========================================
def segment_algae_mask_in_box(crop_image, h_lower=25, h_upper=95, s_thresh=55, v_thresh=45, max_dimension=640):
    if crop_image is None or crop_image.size == 0: return np.zeros((0, 0), dtype=np.uint8)
    orig_h, orig_w = crop_image.shape[:2]
    proc_image = crop_image
    resized = False

    if max_dimension is not None and max_dimension > 0:
        max_dim = max(orig_h, orig_w)
        if max_dim > max_dimension:
            scale_factor = max_dimension / max_dim
            proc_image = cv2.resize(crop_image, (max(1, int(orig_w * scale_factor)), max(1, int(orig_h * scale_factor))), interpolation=cv2.INTER_AREA)
            resized = True

    hsv_image = cv2.cvtColor(proc_image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv_image)
    hue_mask = cv2.inRange(h, h_lower, h_upper)
    _, s_mask = cv2.threshold(s, s_thresh, 255, cv2.THRESH_BINARY)
    _, v_mask = cv2.threshold(v, v_thresh, 255, cv2.THRESH_BINARY)

    adaptive_blocks = [51, 101, 151, 201, 301]
    adaptive_results = []
    max_dim = max(proc_image.shape[:2])
    valid_blocks = [bs for bs in adaptive_blocks if bs < max_dim and bs % 2 == 1]
    if not valid_blocks: valid_blocks = [max(3, (max_dim - 1) if (max_dim - 1) % 2 == 1 else (max_dim - 2))]

    for block_size in valid_blocks:
        try:
            adaptive_mask = cv2.adaptiveThreshold(s, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blockSize=block_size, C=-5)
            adaptive_results.append(adaptive_mask)
        except: continue

    if not adaptive_results: return np.zeros((orig_h, orig_w), dtype=np.uint8)
    final_mask = adaptive_results[0]
    for mask in adaptive_results[1:]: final_mask = cv2.bitwise_or(final_mask, mask)

    final_mask = cv2.bitwise_and(final_mask, s_mask)
    final_mask = cv2.bitwise_and(final_mask, v_mask)
    final_mask = cv2.bitwise_and(final_mask, hue_mask)

    kernel_medium = np.ones((5, 5), np.uint8)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel_medium, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(final_mask, connectivity=8)
    filtered_mask = np.zeros_like(final_mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= 100: filtered_mask[labels == i] = 255
    final_mask = cv2.morphologyEx(filtered_mask, cv2.MORPH_CLOSE, kernel_medium, iterations=1)

    if resized: final_mask = cv2.resize(final_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return final_mask

def compute_total_algae_ratio_union(boxes, orig_img_bgr, seg_max_dimension=640):
    if orig_img_bgr is None: return 0.0, 0.0
    img_h, img_w = orig_img_bgr.shape[:2]
    total_pixels = float(img_h * img_w)
    if total_pixels <= 0: return 0.0, 0.0

    full_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    for b in boxes:
        x1, y1, x2, y2 = max(0, min(int(b[0]), img_w)), max(0, min(int(b[1]), img_h)), max(0, min(int(b[2]), img_w)), max(0, min(int(b[3]), img_h))
        if x2 <= x1 or y2 <= y1: continue
        crop_image = orig_img_bgr[y1:y2, x1:x2]
        if crop_image.size == 0: continue
        local_mask = segment_algae_mask_in_box(crop_image, max_dimension=seg_max_dimension)
        if local_mask.shape[:2] != (y2 - y1, x2 - x1):
            local_mask = cv2.resize(local_mask, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        full_mask[y1:y2, x1:x2] = cv2.bitwise_or(full_mask[y1:y2, x1:x2], local_mask)

    total_algae_pixels = float(np.sum(full_mask == 255))
    return total_algae_pixels, total_algae_pixels / total_pixels

# ==========================================
# 4. 绘图与保存模块 (修复 ValueError 核心逻辑)
# ==========================================
def draw_and_save(im_pil, labels, boxes, scores, save_path, calculate_algae_area=False, orig_img_bgr=None, summary_position='left', gt_boxes=None):
    draw_obj = ImageDraw.Draw(im_pil)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        sum_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
    except:
        font = sum_font = ImageFont.load_default()
    
    img_w, img_h = im_pil.size

    # 绘制右上角的蓝藻占比
    if calculate_algae_area and len(boxes) > 0 and orig_img_bgr is not None:
        _, ratio = compute_total_algae_ratio_union(boxes, orig_img_bgr)
        text = f"Algae Ratio: {ratio * 100:.2f}%"
        tw, th = get_text_size(draw_obj, text, sum_font)
        x_sum = img_w - tw - 20 if summary_position == 'right' else 10
        draw_obj.rectangle([x_sum, 10, x_sum+tw+20, 10+th+20], fill='red')
        draw_obj.text((x_sum+10, 20), text, fill='white', font=sum_font)

    # 绘制真实标签 (GT) 绿框，加入防越界处理
    if gt_boxes is not None:
        for g_box in gt_boxes:
            gx1, gy1 = max(0, int(g_box[0])), max(0, int(g_box[1]))
            gx2, gy2 = min(img_w, int(g_box[2])), min(img_h, int(g_box[3]))
            draw_obj.rectangle([gx1, gy1, gx2, gy2], outline='green', width=4)
            gt_text = "GT"
            tw, th = get_text_size(draw_obj, gt_text, font)
            bg_y0 = max(0, gy1 - th - 4)
            draw_obj.rectangle([gx1, bg_y0, gx1 + tw + 8, gy1], fill='green')
            draw_obj.text((gx1 + 4, max(0, gy1 - th - 2)), gt_text, fill='white', font=font)

    # 绘制模型预测红框，解决 y1 must be >= y0 报错
    for j, b in enumerate(boxes):
        px1, py1 = max(0, int(b[0])), max(0, int(b[1]))
        px2, py2 = min(img_w, int(b[2])), min(img_h, int(b[3]))
        
        draw_obj.rectangle([px1, py1, px2, py2], outline='red', width=3)
        
        label_text = f"{CLASS_NAMES[labels[j].item()]} {scores[j].item():.2f}"
        tw, th = get_text_size(draw_obj, label_text, font)
        
        # 修复：确保背景框底部 py1 永远大于等于顶部 bg_y0
        bg_y0 = max(0, py1 - th - 4)
        draw_obj.rectangle([px1, bg_y0, px1 + tw + 8, py1], fill='red')
        draw_obj.text((px1 + 4, max(0, py1 - th - 2)), label_text, fill='white', font=font)
    
    im_pil.save(save_path)

# ==========================================
# 5. 业务推理与对账主干
# ==========================================
def process_images_single(model, device, file_paths, size=(640, 640), output_dir='torch_results',
                          conf_threshold=0.4, calculate_algae_area=False, summary_position='left',
                          gt_dict=None, business_iou=0.3):
    
    folders = {
        "TP_Success": os.path.join(output_dir, "1_Success_TP_准确发现"),
        "TN_Success": os.path.join(output_dir, "2_Success_TN_抗扰静默"),
        "FP_Fail": os.path.join(output_dir, "3_Fail_FP_乱报警"),
        "FN_Fail": os.path.join(output_dir, "4_Fail_FN_漏检没看到")
    }
    for f in folders.values(): os.makedirs(f, exist_ok=True)

    transforms = T.Compose([T.Resize(size), T.ToTensor()])
    stats = {"Total": len(file_paths), "Task_Success": 0, "TP": 0, "TN": 0, "FP": 0, "FN": 0}

    print("\n🚀 开始执行业务级推理与评测...")
    for file_path in tqdm(file_paths, desc="Processing"):
        filename = os.path.basename(file_path)
        gt_boxes = gt_dict.get(filename, []) if gt_dict else []
        has_algae_gt = len(gt_boxes) > 0

        orig_img_bgr = cv2.imread(file_path) if calculate_algae_area else None
        im_pil = Image.fromarray(cv2.cvtColor(orig_img_bgr, cv2.COLOR_BGR2RGB)) if orig_img_bgr is not None else Image.open(file_path).convert('RGB')
        
        im_data = transforms(im_pil).unsqueeze(0).to(device)
        orig_size = torch.tensor([[im_pil.size[0], im_pil.size[1]]]).to(device)
        
        with torch.no_grad(): output = model(im_data, orig_size)
        labels, boxes, scores = output[0][0], output[1][0], output[2][0]

        mask = scores > conf_threshold
        labels, boxes, scores = labels[mask], boxes[mask], scores[mask]
        boxes, scores, labels = remove_duplicate_boxes(boxes, scores, labels)

        has_pred_alarm = len(boxes) > 0
        category_key = "FN_Fail"
        is_success = False

        if has_algae_gt:
            if has_pred_alarm and check_any_overlap(boxes, gt_boxes, iou_threshold=business_iou):
                is_success, category_key = True, "TP_Success"
                stats["TP"] += 1
            elif has_pred_alarm:
                category_key, stats["FP"] = "FP_Fail", stats["FP"] + 1
            else:
                category_key, stats["FN"] = "FN_Fail", stats["FN"] + 1
        else:
            if not has_pred_alarm:
                is_success, category_key = True, "TN_Success"
                stats["TN"] += 1
            else:
                category_key, stats["FP"] = "FP_Fail", stats["FP"] + 1

        if is_success: stats["Task_Success"] += 1

        out_path = os.path.join(folders[category_key], f"{os.path.splitext(filename)[0]}_result.jpg")
        draw_and_save(im_pil, labels, boxes, scores, out_path, calculate_algae_area, orig_img_bgr, summary_position, gt_boxes=gt_boxes)

    if gt_dict:
        success_rate = (stats["Task_Success"] / stats["Total"]) * 100 if stats["Total"] else 0
        gt_positives = stats["TP"] + stats["FN"]
        gt_negatives = stats["TN"] + stats["FP"]
        
        print("\n" + "="*55)
        print("🏆 水务 Agent 蓝藻巡检业务验收报告")
        print("="*55)
        print(f"✅ 巡检任务综合达标率 : {success_rate:.2f}%  ({stats['Task_Success']}/{stats['Total']})")
        print("-" * 55)
        print(f"🎯 画面级预警发现率   : {(stats['TP']/gt_positives)*100 if gt_positives else 0:.2f}%  (防漏检能力)")
        print(f"🛡️ 纯背景抗干扰静默率 : {(stats['TN']/gt_negatives)*100 if gt_negatives else 0:.2f}%  (防误报能力)")
        print("-" * 55)
        print("📁 可视化图片已自动分拣至以下文件夹：")
        for k, path in folders.items(): print(f"  - {k} -> {path}")
        print("="*55)

# ==========================================
# 6. 主程序入口
# ==========================================
def main(args):
    cfg = YAMLConfig(args.config, resume=args.resume)
    if 'HGNetv2' in cfg.yaml_cfg: cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    state = torch.load(args.resume, map_location='cpu')
    state = state['ema']['module'] if 'ema' in state else state['model']
    cfg.model.load_state_dict(state)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model, self.postprocessor = cfg.model.deploy(), cfg.postprocessor.deploy()
        def forward(self, images, orig_target_sizes):
            return self.postprocessor(self.model(images), orig_target_sizes)

    device = args.device
    model = Model().to(device)
    model.eval()

    gt_dict = load_gt_json(args.gt_json) if args.gt_json else None

    # 支持所有常见图片格式
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
    file_paths = [os.path.join(args.input, f) for f in os.listdir(args.input) if f.lower().endswith(valid_exts)]
    
    if not file_paths:
        print(f"❌ 警告：在 {args.input} 目录下没有找到任何图片，请检查路径！")
        return

    process_images_single(
        model, device, file_paths, cfg.yaml_cfg["eval_spatial_size"], args.output,
        conf_threshold=args.conf_threshold, calculate_algae_area=args.calculate_algae_area,
        summary_position=args.summary_position, gt_dict=gt_dict, business_iou=args.business_iou
    )

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, required=True)
    parser.add_argument('-r', '--resume', type=str, required=True)
    parser.add_argument('-i', '--input', type=str, required=True)
    parser.add_argument('-o', '--output', type=str, default='business_results')
    parser.add_argument('-d', '--device', type=str, default='cuda:0')
    parser.add_argument('--conf_threshold', type=float, default=0.35)
    parser.add_argument('--calculate_algae_area', action='store_true')
    parser.add_argument('--summary_position', type=str, default='right')
    parser.add_argument('--gt_json', type=str, default=None)
    parser.add_argument('--business_iou', type=float, default=0.3)
    args = parser.parse_args()
    main(args)