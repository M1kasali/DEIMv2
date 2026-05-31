import json
import os
from collections import defaultdict

# --- 1. 请修改为您AlgaeDataset_v4的 .json 文件路径 ---

# 训练集 annotation 文件路径
TRAIN_JSON_PATH = "/home/zjl/lxy/dataset/AlgaeDataset_v2_coco/annotations/instances_train.json"

# 验证集 annotation 文件路径
VAL_JSON_PATH = "/home/zjl/lxy/dataset/AlgaeDataset_v2_coco/annotations/instances_val.json"

# --- ------------------------------------ ---


def count_annotations(json_path):
    """
    解析一个 COCO 格式的 json 文件，统计每个类别的标注数量。
    """
    try:
        with open(json_path) as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"\n[错误] 找不到文件: {json_path}")
        print("请确保路径正确。")
        return None, None
    except json.JSONDecodeError:
        print(f"\n[错误] JSON 文件格式错误: {json_path}")
        return None, None

    if 'categories' not in data or 'annotations' not in data:
        print(f"\n[错误] {json_path} 不是一个有效的 COCO 标注文件。")
        return None, None

    # 1. 从 'categories' 字段获取 类别ID -> 类别名称 的映射
    #    (注意：COCO 的 category_id 不一定是从 0 或 1 开始的)
    categories = {cat['id']: cat['name'] for cat in data['categories']}
    
    # 2. 初始化一个基于类别名称的计数器
    counts = {name: 0 for name in categories.values()}
    
    # 3. 遍历所有标注 (annotations)
    for ann in data['annotations']:
        category_id = ann['category_id']
        
        # 找到该 ID 对应的名称
        if category_id in categories:
            class_name = categories[category_id]
            # 计数器 +1
            counts[class_name] += 1
        else:
            print(f"[警告] 找到了一个未在 'categories' 中定义的 category_id: {category_id}")

    return counts, categories

def main():
    print("--- 开始统计数据集 ---")
    
    # 统计训练集
    print(f"\n正在解析训练集: {TRAIN_JSON_PATH}...")
    train_counts, categories_info = count_annotations(TRAIN_JSON_PATH)
    
    if train_counts is None:
        print("无法处理训练集，脚本终止。")
        return

    # 统计验证集
    print(f"\n正在解析验证集: {VAL_JSON_PATH}...")
    val_counts, _ = count_annotations(VAL_JSON_PATH)
    
    if val_counts is None:
        print("无法处理验证集，脚本终止。")
        return

    # 合并并打印总计
    print("\n--- 数据集统计结果 ---")
    
    # 获取所有类别名称并排序 (以 categories_info 为准)
    class_names = sorted(categories_info.values())
    total_counts = defaultdict(int)

    # 打印表头
    print(f"{'类别名称':<20} | {'训练集 (Train)':<15} | {'验证集 (Val)':<15} | {'总计 (Total)':<15}")
    print("-" * 68)

    # 打印每一行
    for name in class_names:
        train_val = train_counts.get(name, 0)
        val_val = val_counts.get(name, 0)
        total = train_val + val_val
        
        # 累加总数
        total_counts['train'] += train_val
        total_counts['val'] += val_val
        total_counts['total'] += total
        
        print(f"{name:<20} | {train_val:<15} | {val_val:<15} | {total:<15}")

    # 打印总计
    print("-" * 68)
    print(f"{'总计':<20} | {total_counts['train']:<15} | {total_counts['val']:<15} | {total_counts['total']:<15}")
    print("--- 统计完成 ---")


if __name__ == "__main__":
    main()