import os
import json
import cv2
from tqdm import tqdm
import numpy as np

def yolo_to_coco(yolo_base_dir, output_dir, class_names):
    """
    将 YOLO 格式的数据集转换为 COCO 格式。

    :param yolo_base_dir: YOLO 数据集的根目录，应包含 images/ 和 labels/ 子目录。
    :param output_dir: COCO json 文件输出目录。
    :param class_names: 一个包含所有类别名称的列表，顺序必须和 YOLO 的 class_id 对应。
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for split in ['train', 'val']:  # 你可以根据需要修改或添加 'test'
        print(f"Processing '{split}' split...")

        image_dir = os.path.join(yolo_base_dir, 'images', split)
        label_dir = os.path.join(yolo_base_dir, 'labels', split)

        if not os.path.exists(image_dir) or not os.path.exists(label_dir):
            print(f"Skipping '{split}' split as directories are not found.")
            continue

        # 初始化 COCO json 结构
        coco_output = {
            "info": {},
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": []
        }

        # 创建 categories
        for i, class_name in enumerate(class_names):
            coco_output["categories"].append({
                "id": i,
                "name": class_name,
                "supercategory": "object"
            })

        image_id_counter = 0
        annotation_id_counter = 0

        image_files = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]

        for image_filename in tqdm(image_files, desc=f"Converting {split} set"):
            image_path = os.path.join(image_dir, image_filename)

            # 读取图片获取尺寸
            try:
                # img = cv2.imread(image_path)
                # 使用numpy读取，再由opencv解码，可以更好地处理中文路径
                img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                height, width, _ = img.shape
            except Exception as e:
                print(f"Error reading image {image_path}: {e}")
                continue

            # 添加 image 信息
            image_info = {
                "id": image_id_counter,
                "file_name": image_filename,
                "width": width,
                "height": height
            }
            coco_output["images"].append(image_info)

            # 处理对应的 label 文件
            label_filename = os.path.splitext(image_filename)[0] + '.txt'
            label_path = os.path.join(label_dir, label_filename)

            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    for line in f.readlines():
                        parts = line.strip().split()
                        if len(parts) != 5:
                            continue

                        class_id, x_center, y_center, bbox_width, bbox_height = map(float, parts)
                        class_id = int(class_id)

                        # YOLO to COCO 坐标转换
                        # 1. 从归一化转为绝对像素
                        abs_x_center = x_center * width
                        abs_y_center = y_center * height
                        abs_width = bbox_width * width
                        abs_height = bbox_height * height

                        # 2. 从中心点坐标转为左上角坐标 (x_min, y_min)
                        x_min = abs_x_center - (abs_width / 2)
                        y_min = abs_y_center - (abs_height / 2)

                        # 创建 annotation 信息
                        annotation_info = {
                            "id": annotation_id_counter,
                            "image_id": image_id_counter,
                            "category_id": class_id,
                            "bbox": [x_min, y_min, abs_width, abs_height],
                            "area": abs_width * abs_height,
                            "iscrowd": 0,
                            "segmentation": []  # 对于检测任务，通常为空
                        }
                        coco_output["annotations"].append(annotation_info)
                        annotation_id_counter += 1

            image_id_counter += 1

        # 保存为 json 文件
        output_json_path = os.path.join(output_dir, f'instances_{split}.json')
        print(f"Saving coco json to {output_json_path}")
        with open(output_json_path, 'w') as f:
            json.dump(coco_output, f, indent=4)


if __name__ == '__main__':
    # --- 1. 修改为你自己的路径 ---
    yolo_dataset_base_dir = 'F:/lxy/dataset/AlgaeDataset_v1_split'  # 数据集根目录
    coco_output_dir = 'F:/lxy/dataset/AlgaeDataset_v1_split/annotations'  # 输出目录

    # --- 2. 修改为你的类别名称 ---
    # !!! 顺序必须和 labels/*.txt 文件中的 class_id 完全对应 !!!
    # 例如，如果 "algae" 在 .txt 中是 0, "boat" 是 1
    class_names_list = ['algae']

    # --- 3. 运行转换 ---
    yolo_to_coco(yolo_dataset_base_dir, coco_output_dir, class_names_list)
    print("Conversion finished!")