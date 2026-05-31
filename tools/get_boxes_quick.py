#!/usr/bin/env python3
"""
快速从单张图片获取框坐标（手动画框）。

用法:
python3 DEIMv2/tools/get_boxes_quick.py --image /path/to/img.jpg
"""

import argparse
import json
import os
from typing import List

import cv2


def main():
    parser = argparse.ArgumentParser(description="手动画框并导出坐标")
    parser.add_argument("--image", type=str, required=True, help="图片路径")
    parser.add_argument("--out-json", type=str, default=None, help="导出的 boxes json 路径")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {args.image}")

    print("操作说明:")
    print("1) 鼠标拖动框选目标")
    print("2) 每画完一个框按 Enter / Space 确认")
    print("3) 画完所有框后按 Esc 结束")

    rois = cv2.selectROIs("Draw Boxes (Enter/Space confirm, Esc finish)", img, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    boxes_xyxy: List[List[int]] = []
    for r in rois:
        x, y, w, h = [int(v) for v in r]
        if w <= 0 or h <= 0:
            continue
        boxes_xyxy.append([x, y, x + w, y + h])

    if not boxes_xyxy:
        print("没有选中任何框。")
        return

    print("\n框坐标 (xyxy):")
    for i, b in enumerate(boxes_xyxy):
        print(f"box{i}: {b}")

    # 直接生成给 test_sam_in_boxes.py 的 --boxes 字符串
    boxes_str = ";".join([f"{b[0]},{b[1]},{b[2]},{b[3]}" for b in boxes_xyxy])
    print("\n可直接复制到 SAM 脚本:")
    print(f'--boxes "{boxes_str}"')

    out_json = args.out_json
    if out_json is None:
        stem = os.path.splitext(os.path.basename(args.image))[0]
        out_json = os.path.join(os.path.dirname(args.image), f"{stem}_boxes.json")

    payload = [{"bbox": b, "score": None} for b in boxes_xyxy]
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n已导出: {out_json}")


if __name__ == "__main__":
    main()
