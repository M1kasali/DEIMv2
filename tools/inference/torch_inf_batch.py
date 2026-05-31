"""
DEIMv2: Real-Time Object Detection Meets DINOv3
Copyright (c) 2025 The DEIMv2 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Batch inference version supporting multiple images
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


# def draw(images, labels, boxes, scores, thrh=0.4, save_paths=None):
#     """Draw bounding boxes on images
    
#     Args:
#         images: List of PIL images
#         labels: Predicted labels for each image
#         boxes: Predicted boxes for each image
#         scores: Predicted scores for each image
#         thrh: Confidence threshold
#         save_paths: List of output paths for each image
#     """
#     if save_paths is None:
#         save_paths = [f'torch_results_{i}.jpg' for i in range(len(images))]
    
#     for i, im in enumerate(images):
#         draw_obj = ImageDraw.Draw(im)

#         scr = scores[i]
#         lab = labels[i][scr > thrh]
#         box = boxes[i][scr > thrh]
#         scrs = scr[scr > thrh]

#         for j, b in enumerate(box):
#             draw_obj.rectangle(list(b), outline='red', width=2)
#             draw_obj.text((b[0], b[1]), text=f"{lab[j].item()} {round(scrs[j].item(), 2)}", fill='blue')

#         im.save(save_paths[i])
#         print(f"Saved: {save_paths[i]}")

def draw(images, labels, boxes, scores, thrh=0.4, save_paths=None):
    """Draw bounding boxes on images with adaptive line width and font size
    
    Args:
        images: List of PIL images
        labels: Predicted labels for each image
        boxes: Predicted boxes for each image
        scores: Predicted scores for each image
        thrh: Confidence threshold
        save_paths: List of output paths for each image
    """
    if save_paths is None:
        save_paths = [f'torch_results_{i}.jpg' for i in range(len(images))]
    
    for i, im in enumerate(images):
        draw_obj = ImageDraw.Draw(im)
        
        # Calculate adaptive line width and font size based on image resolution
        img_width, img_height = im.size
        img_area = img_width * img_height
        
        # Adaptive line width: scale with image resolution
        # Base: 2px for 640x640, scale proportionally
        base_area = 640 * 640
        line_width = max(2, int(4 * (img_area / base_area) ** 0.5))
        
        # Adaptive font size: scale with image resolution
        # Try to load a font, fallback to default if not available
        font_size = max(12, int(20 * (img_area / base_area) ** 0.5))
        try:
            from PIL import ImageFont
            # Try to use a truetype font
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        except:
            try:
                # Fallback for Windows
                font = ImageFont.truetype("arial.ttf", font_size)
            except:
                # Use default font if no truetype font available
                font = ImageFont.load_default()
        
        scr = scores[i]
        lab = labels[i][scr > thrh]
        box = boxes[i][scr > thrh]
        scrs = scr[scr > thrh]

        for j, b in enumerate(box):
            # Draw bounding box
            draw_obj.rectangle(list(b), outline='red', width=line_width)
            
            # Prepare text
            label_text = f"{lab[j].item()} {round(scrs[j].item(), 2)}"
            
            # Calculate text background position
            try:
                # Get text bounding box for better positioning
                text_bbox = draw_obj.textbbox((b[0], b[1]), label_text, font=font)
                text_width = text_bbox[2] - text_bbox[0]
                text_height = text_bbox[3] - text_bbox[1]
            except:
                # Fallback if textbbox not available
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
        print(f"Saved: {save_paths[i]} (Resolution: {img_width}x{img_height}, Line width: {line_width}px, Font size: {font_size}px)")

def process_images_batch(model, device, file_paths, size=(640, 640), output_dir='torch_results'):
    """Process multiple images in batch (faster but uses more memory)
    
    Args:
        model: Detection model
        device: torch device
        file_paths: List of image file paths
        size: Input size for the model
        output_dir: Output directory for results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    images_pil = []
    orig_sizes = []
    output_paths = []
    
    # Load all images
    print(f"Loading {len(file_paths)} images...")
    for file_path in file_paths:
        im_pil = Image.open(file_path).convert('RGB')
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
    im_data = torch.cat(im_data_list, dim=0).to(device)  # [B, 3, H, W]
    orig_sizes_tensor = torch.tensor(orig_sizes).to(device)  # [B, 2]
    
    # Inference
    print(f"Running inference on batch of {len(file_paths)} images...")
    with torch.no_grad():
        output = model(im_data, orig_sizes_tensor)
    labels, boxes, scores = output
    
    # Draw and save results
    draw(images_pil, labels, boxes, scores, save_paths=output_paths)
    print(f"Batch processing complete. Results saved to '{output_dir}'")


def process_images_single(model, device, file_paths, size=(640, 640), output_dir='torch_results'):
    """Process multiple images one by one (slower but uses less memory)
    
    Args:
        model: Detection model
        device: torch device
        file_paths: List of image file paths
        size: Input size for the model
        output_dir: Output directory for results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    transforms = T.Compose([
        T.Resize(size),
        T.ToTensor(),
    ])
    
    for idx, file_path in enumerate(file_paths):
        print(f"Processing [{idx+1}/{len(file_paths)}]: {os.path.basename(file_path)}")
        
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
        
        draw([im_pil], labels, boxes, scores, save_paths=[output_path])
    
    print(f"All images processed. Results saved to '{output_dir}'")


def process_single_image(model, device, file_path, size=(640, 640), output_path='torch_results.jpg'):
    """Process a single image (original function)"""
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

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    draw([im_pil], labels, boxes, scores, save_paths=[output_path])
    print(f"Image processing complete. Result saved to '{output_path}'")


def process_video(model, device, file_path, size=(640, 640), output_path='torch_results.mp4'):
    """Process video file"""
    cap = cv2.VideoCapture(file_path)

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    # Ensure output directory exists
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

        # Convert frame to PIL image
        frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        w, h = frame_pil.size
        orig_size = torch.tensor([[w, h]]).to(device)

        im_data = transforms(frame_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(im_data, orig_size)
        labels, boxes, scores = output

        # Draw detections on the frame (use a temp path)
        temp_path = 'temp_frame.jpg'
        draw([frame_pil], labels, boxes, scores, save_paths=[temp_path])
        
        # Read back the drawn image
        frame_pil = Image.open(temp_path)
        
        # Convert back to OpenCV image
        frame = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)

        # Write the frame
        out.write(frame)
        frame_count += 1

        if frame_count % 10 == 0:
            print(f"Processed {frame_count} frames...")

    cap.release()
    out.release()
    
    # Clean up temp file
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

    # Load train mode state and convert to deploy mode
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
    model.eval()  # Set to evaluation mode
    img_size = cfg.yaml_cfg["eval_spatial_size"]

    input_path = args.input
    
    # Case 1: Input is a directory
    if os.path.isdir(input_path):
        file_paths = get_image_files(input_path)
        
        if not file_paths:
            print(f"No images found in directory: {input_path}")
            return
        
        print(f"Found {len(file_paths)} images in directory: {input_path}")
        
        # Process in batches or single
        if args.batch_size > 1 and len(file_paths) > 1:
            # Split into batches
            for i in range(0, len(file_paths), args.batch_size):
                batch = file_paths[i:i+args.batch_size]
                print(f"\n--- Processing batch {i//args.batch_size + 1} ({len(batch)} images) ---")
                process_images_batch(model, device, batch, img_size, args.output)
        else:
            # Process one by one
            process_images_single(model, device, file_paths, img_size, args.output)
    
    # Case 2: Input is a single file
    elif os.path.isfile(input_path):
        ext = os.path.splitext(input_path)[1].lower()
        
        if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']:
            # Single image
            output_filename = f"{os.path.splitext(os.path.basename(input_path))[0]}_result{ext}"
            output_path = os.path.join(args.output, output_filename)
            process_single_image(model, device, input_path, img_size, output_path)
        else:
            # Video
            output_filename = f"{os.path.splitext(os.path.basename(input_path))[0]}_result.mp4"
            output_path = os.path.join(args.output, output_filename)
            process_video(model, device, input_path, img_size, output_path)
    
    else:
        print(f"Error: Invalid input path: {input_path}")
        print("Input should be either an image file, a video file, or a directory containing images.")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='DEIMv2 Batch Inference Tool')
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
                        help='Batch size for processing multiple images (default: 1, means process one by one)')
    args = parser.parse_args()
    
    main(args)