# -*- coding: utf-8 -*-
"""
SarCropDataset
读取由 make_patches_* 脚本切出来的 patch（vv/vh/labels 的 .npy），
按 split('train'/'val'/'test') 返回 (x, y)：
  x: torch.float32, shape [24, 128, 128]，前12通道=VV，后12通道=VH
  y: torch.long,     shape [128, 128]，值域 0~8（0为背景）
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SarCropDataset(Dataset):
    def __init__(self, root_dir: str, split: str = "train", transform=None, use_remapped_labels=True):
        """
        Args:
            root_dir: 例如 r'D:/Feng/SAR/project/dataset_crop' 或 './dataset_crop'
            split: 'train' / 'val' / 'test'
            transform: 可选的自定义变换函数，签名 transform(x, y) -> (x, y)
            use_remapped_labels: 是否使用重映射后的标签文件（推荐True）
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.use_remapped_labels = use_remapped_labels
        
        # 标签重映射字典（仅在use_remapped_labels=False时使用）
        self.label_mapping = {
            0: 0,   # 背景 -> 背景
            1: 1,   # 作物类型1 -> 作物类型1
            2: 2,   # 作物类型2 -> 作物类型2
            3: 3,   # 作物类型3 -> 作物类型3
            4: 4,   # 作物类型4 -> 作物类型4
            6: 5,   # 作物类型5 -> 作物类型5
            8: 6,   # 作物类型6 -> 作物类型6
            10: 7,  # 作物类型7 -> 作物类型7
            12: 8,  # 作物类型8 -> 作物类型8
            # 其他未知标签映射到背景
        }

        # 子目录
        self.dir_vv = os.path.join(root_dir, "vv")
        self.dir_vh = os.path.join(root_dir, "vh")
        
        # 标签目录（现在labels目录包含重映射后的标签）
        self.dir_lb = os.path.join(root_dir, "labels")
        
        # 检查标签目录是否存在
        if not os.path.exists(self.dir_lb):
            raise FileNotFoundError(f"标签目录不存在: {self.dir_lb}")
        
        # 由于labels目录现在包含重映射后的标签，强制使用重映射模式
        if not use_remapped_labels:
            print("注意: labels目录现在包含重映射后的标签，自动启用use_remapped_labels=True")
            self.use_remapped_labels = True

        # 读取索引
        index_csv = os.path.join(root_dir, "index.csv")
        if not os.path.exists(index_csv):
            raise FileNotFoundError(f"index.csv not found: {index_csv}")

        df = pd.read_csv(index_csv)
        if "split" not in df.columns or "x" not in df.columns or "y" not in df.columns:
            raise ValueError("index.csv 必须包含列：split, x, y")

        self.samples = df[df["split"] == split].reset_index(drop=True)
        if len(self.samples) == 0:
            raise RuntimeError(f"{split} split 为空，请检查 index.csv 的划分。")

    def __len__(self):
        return len(self.samples)

    def _patch_name(self, row) -> str:
        # 统一命名：{split}__{x}_{y}.npy
        x = int(row["x"])
        y = int(row["y"])
        return f"{self.split}__{x}_{y}.npy"

    def __getitem__(self, idx: int):
        row = self.samples.iloc[idx]
        name = self._patch_name(row)

        vv_path = os.path.join(self.dir_vv, name)
        vh_path = os.path.join(self.dir_vh, name)
        lb_path = os.path.join(self.dir_lb, name)

        if not (os.path.exists(vv_path) and os.path.exists(vh_path) and os.path.exists(lb_path)):
            raise FileNotFoundError(f"patch 缺失：\n{vv_path}\n{vh_path}\n{lb_path}")

        vv = np.load(vv_path)  # [12,128,128] float32
        vh = np.load(vh_path)  # [12,128,128] float32
        y  = np.load(lb_path)  # [128,128]     uint8

        # 拼接 24 通道
        x = np.concatenate([vv, vh], axis=0).astype(np.float32)  # [24,128,128]

        # to torch
        x = torch.from_numpy(x).float()
        y = torch.from_numpy(y).long()
        
        # 标签处理：如果使用原始标签，需要运行时重映射
        if not self.use_remapped_labels:
            y_remapped = torch.zeros_like(y)
            for original_label, new_label in self.label_mapping.items():
                y_remapped[y == original_label] = new_label
            # 将未知标签映射到背景（0）
            mask = torch.zeros_like(y, dtype=torch.bool)
            for original_label in self.label_mapping.keys():
                mask |= (y == original_label)
            y_remapped[~mask] = 0  # 未知标签设为背景
            y = y_remapped
        # 如果使用重映射后的标签文件，标签已经是连续的0-8，无需额外处理

        # 可选：在这里做归一化/数据增强（自行按需实现）
        if self.transform is not None:
            x, y = self.transform(x, y)

        return x, y
