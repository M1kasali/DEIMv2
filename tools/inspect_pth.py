import torch
import os

# ================= 配置区域 =================
PTH_PATH = "/home/zjl/lxy/DEIMv2/outputs/2025-4-14/algae_dinov3_m_coco_test/eval.pth"
# ============================================

def inspect_pth_level2(file_path):
    print(f"🔍 正在全景扫描文件: {file_path}\n")
    
    try:
        data = torch.load(file_path, map_location='cpu')
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return

    if isinstance(data, dict):
        print("=" * 50)
        print(f"📦 这是一个字典，包含 {len(data)} 个大抽屉 (Keys)。正在依次扫描：")
        print("=" * 50)
        
        for i, (key, value) in enumerate(data.items()):
            val_type = type(value).__name__
            print(f"[{i+1}] 抽屉名 (Key): 【 {key} 】 ---> 装的类型: {val_type}")
            
            # 如果里面装的是列表或字典，顺便看看装了多少条数据
            if isinstance(value, (list, dict)):
                print(f"      └─ 包含数据量: {len(value)} 条")
                
            # 针对可能是我们需要的预测结果，偷看一眼它的内部结构
            if isinstance(value, list) and len(value) > 0 and key not in ['params']:
                sample = value[0]
                if isinstance(sample, dict):
                    print(f"      └─ 列表内单条数据的字段: {list(sample.keys())}")
    else:
        print(f"数据不是字典，最外层类型是: {type(data)}")

if __name__ == "__main__":
    inspect_pth_level2(PTH_PATH)