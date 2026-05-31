
import torch
from safetensors.torch import load_file
import sys

# --- 1. 请修改这两个文件的路径 ---

# 官方渠道下载的 .safetensors 文件路径
safetensors_path = "F:/lxy/DEIMv2/ckpts/dinov3-vitb16-pretrain-lvd1689m/model.safetensors"

# 私人渠道下载的 .pth 文件路径
pth_path = "F:/lxy/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"

# --- 2. 开始验证 ---

print("开始终极验证：忽略层名，直接对比权重结构与数值...")

try:
    # 加载两个模型的权重字典
    print(f"正在加载官方源文件 (.safetensors): {safetensors_path}")
    safetensors_dict = load_file(safetensors_path)

    print(f"正在加载私人渠道文件 (.pth): {pth_path}")
    # 【安全措施】请确保在沙盒环境（如Google Colab）中运行
    target_checkpoint = torch.load(pth_path, map_location="cpu")

    # --- 已修复的、更稳健的逻辑 ---
    pth_dict = None  # 先初始化变量
    if isinstance(target_checkpoint, dict):
        # 优先尝试常见的检查点关键字
        if 'state_dict' in target_checkpoint:
            pth_dict = target_checkpoint['state_dict']
            print("检测到 .pth 文件是检查点, 已提取 'state_dict'。")
        elif 'model' in target_checkpoint:
            pth_dict = target_checkpoint['model']
            print("检测到 .pth 文件是检查点, 已提取 'model'。")
        else:
            # 如果没有特定关键字，则假定整个字典就是权重
            pth_dict = target_checkpoint
            print("未找到'state_dict'或'model'键, 假设整个文件为权重字典。")
    else:
        print(f"❌ 错误：加载的 .pth 文件不是预期的字典格式，无法处理。文件类型为: {type(target_checkpoint)}")
        sys.exit(1)

    if pth_dict is None:
        print("❌ 致命错误: 未能从 .pth 文件中成功提取权重字典。")
        sys.exit(1)

    print("权重加载完毕，开始结构性比较...")

    # --- 步骤 1: 比较权重层数 ---
    safetensors_tensors = list(safetensors_dict.values())
    pth_tensors = list(pth_dict.values())

    if len(safetensors_tensors) != len(pth_tensors):
        print(f"\n❌ 验证失败：权重层数不匹配！")
        print(f"   - .safetensors 文件包含 {len(safetensors_tensors)} 层权重。")
        print(f"   - .pth 文件包含 {len(pth_tensors)} 层权重。")
        sys.exit(1)

    print(f"\n✅ 步骤 1/3 通过：权重层数相同，均为 {len(safetensors_tensors)} 层。")

    # --- 步骤 2 & 3: 逐一比较每一层的形状和数值 ---
    all_match = True
    for i in range(len(safetensors_tensors)):
        safetensors_tensor = safetensors_tensors[i]
        pth_tensor = pth_tensors[i]

        # 步骤 2: 比较形状
        if safetensors_tensor.shape != pth_tensor.shape:
            print(f"\n❌ 验证失败：第 {i} 层的权重形状不匹配！")
            print(f"   - .safetensors 中的形状: {safetensors_tensor.shape}")
            print(f"   - .pth 中的形状: {pth_tensor.shape}")
            all_match = False
            break

        # 步骤 3: 比较数值
        if not torch.equal(safetensors_tensor, pth_tensor):
            print(f"\n❌ 验证失败：第 {i} 层的权重数值不匹配！")
            all_match = False
            break

    if all_match:
        print("✅ 步骤 2/3 通过：所有对应层的权重形状完全一致。")
        print("✅ 步骤 3/3 通过：所有对应层的权重数值完全相等。")
        print("\n🎉 结论：验证成功！可以确定两个文件是同一个模型的不同实现版本。")
        print("私人渠道的 .pth 文件是真实的。")
    else:
        print("\n🔥 结论：验证失败！两个文件并非同一个模型。")

except Exception as e:
    print(f"\n❌ 在执行验证时发生错误: {e}")