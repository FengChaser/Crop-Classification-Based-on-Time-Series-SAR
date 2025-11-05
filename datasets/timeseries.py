# datasets/timeseries.py
import os
import csv
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
import torch
from torch.utils.data import Dataset

class SARTimeSeriesDataset(Dataset):
    def __init__(self, root: str, split: str = "train", mode: str = "ts", ignore_index=None, classes_keep=None, normalize: str = "channel"):
        # split: str = "train",
        # mode: str = "ts",          # "ts" or "flat"
        # ignore_index: Optional[int] = None,  # 可选忽略背景类; 设为None则不过滤
        # classes_keep: Optional[List[int]] = None,  # 若需要只保留 {1..} 类，可传入
        # normalize: str = "channel", # "channel" 以通道统计标准化；"none" 不处理

        super().__init__()
        self.root = Path(root)
        self.mode = mode
        self.ignore_index = ignore_index
        self.classes_keep = set(classes_keep) if classes_keep else None
        self.normalize = normalize
        self.split = split  # 记录当前数据集分割
        index_csv = self.root / "index.csv"
        assert index_csv.exists(), f"index csv not found: {index_csv}"
        self.items = []
        with open(index_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r["split"] != split:
                    continue
                name = r["name"]
                self.items.append(name)

        self.vv_dir = self.root / "vv"
        self.vh_dir = self.root / "vh"
        self.lb_dir = self.root / "labels"
        assert self.vv_dir.exists() and self.vh_dir.exists() and self.lb_dir.exists()

        # 预统计（可选）：为了快速标准化，使用近似常数（也可换成运行时逐样本标准化）
        self.eps = 1e-6

    def __len__(self):
        return len(self.items)

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        # x: numpy float32
        if self.normalize == "none":
            return x
        if self.mode == "ts":
            # (T,C,H,W) → 按通道(每个时间极化)或每个band归一化
            # 这里按每个band（T*C）零均值单位方差
            T, C, H, W = x.shape
            x = x.reshape(T*C, H, W)
            for i in range(T*C):
                mu = np.nanmean(x[i])
                std = np.nanstd(x[i]) + self.eps
                x[i] = (x[i] - mu) / std
            x = x.reshape(T, C, H, W)
            return x
        else:
            # flat: (C=24,H,W)
            C, H, W = x.shape
            for i in range(C):
                mu = np.nanmean(x[i])
                std = np.nanstd(x[i]) + self.eps
                x[i] = (x[i] - mu) / std
            return x

    def __getitem__(self, idx: int):
        name = self.items[idx]
        vv = np.load(self.vv_dir / f"{self.split}__{name}.npy")
        vh = np.load(self.vh_dir / f"{self.split}__{name}.npy")
        lb = np.load(self.lb_dir / f"{self.split}__{name}.npy")

        # vv,vh: (12,H,W)
        if self.mode == "ts":
            x = np.stack([vv, vh], axis=1)  # (12,2,H,W)
        else:
            x = np.concatenate([vv, vh], axis=0)  # (24,H,W)

        x = x.astype(np.float32)
        lb = lb.astype(np.uint8)

        # 可选：只保留某些类别，其它置为 ignore
        if self.classes_keep is not None:
            mask = ~np.isin(lb, list(self.classes_keep))
            if self.ignore_index is not None:
                lb[mask] = self.ignore_index

        # 归一化
        x = self._normalize(x)

        # to Tensor
        if self.mode == "ts":
            x = torch.from_numpy(x)                       # (T,2,H,W)
        else:
            x = torch.from_numpy(x)                       # (24,H,W)
        lb = torch.from_numpy(lb).long()                  # (H,W)
        return x, lb
