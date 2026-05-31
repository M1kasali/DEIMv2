import fiftyone as fo

# --- 需要你修改的部分 ---
# COCO 格式的 json 标注文件路径
annotation_path = "F:/lxy/dataset/AlgaeDataset_v1_split/annotations/instances_train.json"

# 对应的图片文件夹路径
image_dir = "F:/lxy/dataset/AlgaeDataset_v1_split/images/train"
# -------------------------


# 创建或加载一个 FiftyOne 数据集
# name 可以随便取，persistent=True 表示关闭脚本后数据集配置会保留
dataset = fo.Dataset.from_dir(
    dataset_type=fo.types.COCODetectionDataset,
    data_path=image_dir,
    labels_path=annotation_path,
    name="my_algae_check",
    persistent=True,
)

# 启动 FiftyOne App (会自动打开一个浏览器窗口)
session = fo.launch_app(dataset)

print("FiftyOne App is running. Press Ctrl+C in this terminal to stop it.")
# 让脚本保持运行，以便你可以使用 App
session.wait()