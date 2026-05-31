"""
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import argparse
import os
import subprocess
import sys
import time

import fiftyone as fo
import fiftyone.core.fields as fof
import fiftyone.core.labels as fol
import fiftyone.core.models as fom
import fiftyone.zoo as foz
import torch
import torchvision.transforms as transforms
import tqdm
from fiftyone import ViewField as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))
from engine.core import YAMLConfig

# ================= 新增：业务指标计算函数 =================
def calculate_business_metrics(predictions_view, gt_field, pred_field):
    tp = 0  # 真实有蓝藻，且报了警
    fp = 0  # 真实无蓝藻，但误报了
    fn = 0  # 真实有蓝藻，但漏报了
    gt_positives = 0
    pred_positives = 0
    gt_negatives = 0

    print("\n🔍 正在分析底层预测数据，计算业务指标...")
    for sample in predictions_view:
        # 1. 检查真实标签 (有没有蓝藻)
        gt_labels = sample[gt_field]
        has_gt = False
        if gt_labels is not None and len(gt_labels.detections) > 0:
            has_gt = True

        # 2. 检查模型预测 (有没有画及格的框)
        pred_labels = sample[pred_field]
        has_pred = False
        if pred_labels is not None and len(pred_labels.detections) > 0:
            has_pred = True

        # 3. 核心统计逻辑
        if has_gt:
            gt_positives += 1
            if has_pred:
                tp += 1
            else:
                fn += 1
        else:
            gt_negatives += 1
            if has_pred:
                fp += 1

        if has_pred:
            pred_positives += 1

    # 4. 计算最终比率
    recall = tp / gt_positives if gt_positives > 0 else 0
    precision = tp / pred_positives if pred_positives > 0 else 0

    print("\n" + "="*45)
    print("🏆 水务 Agent 蓝藻巡检业务指标报告")
    print("="*45)
    print(f"📊 基础数据盘点:")
    print(f"  - 参与评估的总图片数: {len(predictions_view)}")
    print(f"  - 真实包含蓝藻的图片: {gt_positives}")
    print(f"  - 真实纯水面(负样本): {gt_negatives}")
    print(f"  - 模型触发报警的图片: {pred_positives}")
    print("-" * 45)
    print(f"🚀 【核心业务战报】:")
    print(f"  - 画面级检出率 (防漏检能力): {recall:.2%}  ({tp}/{gt_positives})")
    print(f"  - 有效预警准确率 (防误报能力): {precision:.2%}  ({tp}/{pred_positives})")
    print("="*45)
# ==========================================================


def kill_existing_mongod():
    try:
        result = subprocess.run(['ps', 'aux'], stdout=subprocess.PIPE)
        processes = result.stdout.decode('utf-8').splitlines()

        for process in processes:
            if 'mongod' in process and '--dbpath' in process:
                pid = int(process.split()[1])
                print(f"Killing existing mongod process with PID: {pid}")
                os.kill(pid, 9)
    except Exception as e:
        print(f"Error occurred while killing mongod: {e}")

kill_existing_mongod()

label_map = {
    0: 'algae', 1: 'bga_particulate', 2: 'bga_streaks', 3: 'bga_scum', 4: 'bga_yellow', 5: 'bga_white'
}

class CustomModel(fom.Model):
    def __init__(self, cfg):
        super().__init__()
        self.model = cfg.model.eval().cuda()
        self.postprocessor = cfg.postprocessor.eval().cuda()
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((640, 640)), 
        ])

    @property
    def media_type(self): return "image"
    @property
    def has_logits(self): return False
    @property
    def has_embeddings(self): return False
    @property
    def ragged_batches(self): return False
    @property
    def transforms(self): return None
    @property
    def preprocess(self): return True
    @preprocess.setter
    def preprocess(self, value): pass

    def _convert_predictions(self, predictions):
        class_labels, bboxes, scores = predictions[0]['labels'], predictions[0]['boxes'], predictions[0]['scores']
        detections = []
        for label, bbox, score in zip(class_labels, bboxes, scores):
            detection = fol.Detection(
                label=label_map[label.item()],
                bounding_box=[
                    bbox[0] / 640,
                    bbox[1] / 640,
                    (bbox[2] - bbox[0]) / 640,
                    (bbox[3] - bbox[1]) / 640
                ],
                confidence=score
            )
            detections.append(detection)
        return fol.Detections(detections=detections)

    def predict(self, image):
        image = Image.fromarray(image).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).cuda()
        outputs = self.model(image_tensor)
        orig_target_sizes = torch.tensor([[640, 640]]).cuda()
        predictions = self.postprocessor(outputs, orig_target_sizes)
        return self._convert_predictions(predictions)

    def predict_all(self, images):
        image_tensors = []
        for image in images:
            image = Image.fromarray(image)
            image_tensor = self.transform(image)
            image_tensors.append(image_tensor)
        image_tensors = torch.stack(image_tensors).cuda()
        outputs = self.model(image_tensors)
        orig_target_sizes = torch.tensor([[640, 640] for image in images]).cuda()
        predictions = self.postprocessor(outputs, orig_target_sizes)
        return [self._convert_predictions(pred) for pred in predictions]

def main(args):
    try:
        dataset_name = "algae-test-dataset-v2" # 改个新名字防冲突
        
        if fo.dataset_exists(dataset_name):
            fo.delete_dataset(dataset_name)

        print("Loading local custom dataset...")
        dataset = fo.Dataset.from_dir(
            dataset_type=fo.types.COCODetectionDataset,
            # 自动帮你修正为了 Algae_Dataset2
            data_path="/home/zjl/lxy/dataset/algae_dataset/Algae_Dataset2/images/test",
            labels_path="/home/zjl/lxy/dataset/algae_dataset/Algae_Dataset2/annotations/instances_test.json",
            name=dataset_name,
        )
        dataset.persistent = False 

        session = fo.launch_app(dataset, port=args.port)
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
            raise AttributeError('only support resume to load model.state_dict by now.')

        cfg.model.load_state_dict(state)
        
        # 移除了 take(500)，现在它会公平地测试你所有的图（包括负样本）
        predictions_view = dataset 

        model = CustomModel(cfg)
        L = model.model.decoder.decoder.eval_idx
        
        # 业务报警阈值，你可以随时在这里调整！
        CONF_THRESH = 0.35
        
        for i in [L]:
            model.model.decoder.decoder.eval_idx = i
            label_field = "predictions{:d}".format(i)
            print(f"正在进行模型推理 (Label Field: {label_field})...")
            predictions_view.apply_model(model, label_field=label_field)

        for i in [L]:
            label_field = "predictions{:d}".format(i)
            # 过滤掉低分预测框
            predictions_view = predictions_view.filter_labels(label_field, F("confidence") > CONF_THRESH, only_matches=False)
            
            # 触发我们刚才写的核心业务指标计算函数
            # 注意：fiftyone COCO 加载的默认真实标签字段叫 ground_truth
            calculate_business_metrics(predictions_view, gt_field="ground_truth", pred_field=label_field)

            eval_key = "eval{:d}".format(i)
            _ = predictions_view.evaluate_detections(
                label_field,
                gt_field="ground_truth", 
                eval_key=eval_key,
                compute_mAP=False, # 关闭底层的耗时 mAP 计算，我们只看业务指标
            )

        if os.path.exists("saved_predictions_view"):
            import shutil
            shutil.rmtree("saved_predictions_view")
            
        predictions_view.export(
            export_dir="saved_predictions_view",
            dataset_type=fo.types.FiftyOneDataset
        )

        session.view = predictions_view
        print("\nVisualization ready! Please check the FiftyOne App.")
        while True:
            time.sleep(1)
            
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        print("Shutting down session")
        if 'session' in locals():
            session.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str)
    parser.add_argument('--resume', '-r', type=str)
    parser.add_argument('--port', '-p', type=int)
    args = parser.parse_args()

    main(args)