# models/unet_convlstm.py
import torch
import torch.nn as nn
from typing import Tuple

def conv3x3(in_ch, out_ch, s=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, stride=s, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )

class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch, hidden_ch, k=3, padding=1):
        super().__init__()
        self.hidden_ch = hidden_ch
        self.conv = nn.Conv2d(in_ch + hidden_ch, 4*hidden_ch, k, padding=padding)

    def forward(self, x, h, c):
        # x: (B,in_ch,H,W), h,c: (B,hidden,H,W)
        if h is None:
            size_h = [x.size(0), self.hidden_ch, x.size(2), x.size(3)]
            h = torch.zeros(size_h, device=x.device, dtype=x.dtype)
            c = torch.zeros(size_h, device=x.device, dtype=x.dtype)
        cat = torch.cat([x, h], dim=1)
        gates = self.conv(cat)
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i); f = torch.sigmoid(f); o = torch.sigmoid(o); g = torch.tanh(g)
        c = f*c + i*g
        h = o*torch.tanh(c)
        return h, c

class TimeEncoder(nn.Module):
    """把 (T,2,H,W) 时序做逐层编码（2D卷积后 → ConvLSTM 聚合）"""
    def __init__(self, in_pol=2, base=32):
        super().__init__()
        # 逐帧共享的特征抽取
        self.frame = nn.Sequential(
            conv3x3(in_pol, base),
            conv3x3(base, base),
        )
        self.lstm = ConvLSTMCell(base, base)

    def forward(self, x):
        # x: (B,T,2,H,W)
        B, T, C, H, W = x.size()
        h = c = None
        feats = []
        for t in range(T):
            f = self.frame(x[:,t])     # (B,base,H,W)
            h, c = self.lstm(f, h, c)  # (B,base,H,W)
            feats.append(h)
        # 返回最后时刻的聚合表示（也可做时序池化/加权）
        return h

class UNetDecoder(nn.Module):
    def __init__(self, ch=32, num_classes=12, deep=3):
        super().__init__()
        # 保持分辨率不变的轻量解码块
        self.block = nn.Sequential(
            conv3x3(ch, ch),
            conv3x3(ch, ch),
        )
        self.head = nn.Conv2d(ch, num_classes, 1)

    def forward(self, x):
        x = self.block(x)        # 不改变 H,W
        out = self.head(x)       # (B,num_classes,H,W)
        return out

class UNetConvLSTM(nn.Module):
    """
    输入两种形态：
      mode="ts":  x (B,T=12,C=2,H,W)
      mode="flat":x (B,C=24,H,W) —— 会先 reshape 为 (B,12,2,H,W)
    """
    def __init__(self, num_classes: int, mode: str = "ts", base: int = 32):
        super().__init__()
        self.mode = mode
        self.encoder = TimeEncoder(in_pol=2, base=base)
        self.decoder = UNetDecoder(ch=base, num_classes=num_classes)

    def forward(self, x):
        if self.mode == "flat":
            # (B,24,H,W) → (B,12,2,H,W)
            B, C, H, W = x.shape
            assert C % 2 == 0
            T = C // 2
            x = x.view(B, T, 2, H, W)
        # x: (B,T,2,H,W)
        enc = self.encoder(x)    # (B,base,H,W)
        out = self.decoder(enc)  # (B,num_classes,H,W)
        return out
