import torch
import torch.nn as nn
from typing import List

# 复用 UNet2D 中的基础块，保持风格一致
from .unet2d import DoubleConv2d, Down2d, Up2d


class TemporalSoftmaxAttn(nn.Module):
    """
    简化版时序注意力：对同一尺度的 T 帧特征做软注意力汇聚。
    输入：feats (B, T, C, H, W)
    输出：agg (B, C, H, W)
    机制：针对每个时刻的特征，利用 1x1 卷积生成分数 → 沿 T 维 softmax → 加权求和。
    """

    def __init__(self, in_ch: int, temperature: float = 1.0):
        super().__init__()
        self.score = nn.Conv2d(in_ch, 1, kernel_size=1)
        self.temperature = temperature

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = feats.shape
        flat = feats.view(B * T, C, H, W)
        scores = self.score(flat)  # (B*T,1,H,W)
        scores = scores.view(B, T, 1, H, W) / max(self.temperature, 1e-6)
        weights = torch.softmax(scores, dim=1)  # (B,T,1,H,W)

        weights = weights.expand(-1, -1, C, -1, -1)  # 广播到通道维
        agg = (weights * feats).sum(dim=1)  # (B,C,H,W)
        return agg


class UTaeLight(nn.Module):
    """
    U-TAE 简化版：
    - 逐帧共享 2D 编码器，提取多尺度特征 (C, H, W)
    - 在每个尺度上执行时序软注意力，聚合为单帧特征
    - U-Net 解码器自顶向下融合，输出 logits

    输入：
      mode="ts":   x (B, T=12, C=2, H, W)
      mode="flat": x (B, C=24, H, W) —— 先 reshape 为 (B,12,2,H,W)
    输出：
      logits (B, num_classes, H, W)
    """

    def __init__(self, num_classes: int, mode: str = "ts", base: int = 32, temperature: float = 1.0):
        super().__init__()
        self.mode = mode

        # 共享 2D 编码器（每个时刻同一套权重）
        self.enc1 = DoubleConv2d(2, base)
        self.down2 = Down2d(base, base * 2)
        self.down3 = Down2d(base * 2, base * 4)

        # 各尺度的时序注意力聚合
        self.att1 = TemporalSoftmaxAttn(base, temperature=temperature)
        self.att2 = TemporalSoftmaxAttn(base * 2, temperature=temperature)
        self.att3 = TemporalSoftmaxAttn(base * 4, temperature=temperature)

        # 解码器（与 UNet2D 的 Up2d 保持一致）
        self.up2 = Up2d(base * 4, base * 2, base * 2)
        self.up1 = Up2d(base * 2, base, base)
        self.out_conv = nn.Conv2d(base, num_classes, kernel_size=1)

    def _to_ts(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "flat":
            # (B,24,H,W) → (B,12,2,H,W)
            B, C, H, W = x.shape
            assert C % 2 == 0, "flat 模式下通道数必须为 2*T"
            T = C // 2
            x = x.view(B, T, 2, H, W)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._to_ts(x)  # (B,T,2,H,W)
        B, T, C, H, W = x.shape

        e1_list: List[torch.Tensor] = []
        e2_list: List[torch.Tensor] = []
        e3_list: List[torch.Tensor] = []

        # 逐时刻编码
        for t in range(T):
            f1 = self.enc1(x[:, t])             # (B, base, H, W)
            f2 = self.down2(f1)                 # (B, 2b, H/2, W/2)
            f3 = self.down3(f2)                 # (B, 4b, H/4, W/4)
            e1_list.append(f1)
            e2_list.append(f2)
            e3_list.append(f3)

        # 堆叠为 (B,T,C,H,W)
        e1 = torch.stack(e1_list, dim=1)
        e2 = torch.stack(e2_list, dim=1)
        e3 = torch.stack(e3_list, dim=1)

        # 时序注意力聚合
        a1 = self.att1(e1)  # (B, base, H, W)
        a2 = self.att2(e2)  # (B, 2b, H/2, W/2)
        a3 = self.att3(e3)  # (B, 4b, H/4, W/4)

        # 解码器融合
        d2 = self.up2(a3, a2)  # → (B, 2b, H/2, W/2)
        d1 = self.up1(d2, a1)  # → (B, b, H, W)
        logits = self.out_conv(d1)
        return logits