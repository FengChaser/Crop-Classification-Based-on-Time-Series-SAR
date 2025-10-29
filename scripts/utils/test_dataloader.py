# -*- coding: utf-8 -*-
"""
快速验证 DataLoader 是否工作正常：
- 路径指向你的 dataset_crop
- 打印一个 batch 的形状与类别统计
"""

import os
import sys
import torch
from torch.utils.data import DataLoader
import numpy as np

# 添加项目根目录到Python路径，以便导入datasets模块
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from datasets.sar_crop_dataset import SarCropDataset

# === 修改成你的数据集路径（相对或绝对都行） ===
ROOT_DIR = r"./dataset_crop"  # 或 r"D:/Feng/SAR/project/dataset_crop"
BATCH_SIZE = 4
NUM_WORKERS = 2

def main():
    train_set = SarCropDataset(ROOT_DIR, split="train")
    val_set   = SarCropDataset(ROOT_DIR, split="val")
    test_set  = SarCropDataset(ROOT_DIR, split="test")

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # 取一个 batch 看看
    x, y = next(iter(train_loader))
    print("train batch -> x:", x.shape, " y:", y.shape)  # [B,24,128,128], [B,128,128]

    # 粗略看一下标签的值域与分布
    y_np = y.numpy()
    unique, counts = np.unique(y_np, return_counts=True)
    print("label unique/counts:", dict(zip(unique.tolist(), counts.tolist())))

if __name__ == "__main__":
    main()
