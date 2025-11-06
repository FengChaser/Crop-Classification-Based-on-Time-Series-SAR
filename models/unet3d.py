import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv3d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)

class Down3d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        # 仅在空间上下采样，保持时间维
        self.pool = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.conv = DoubleConv3d(in_ch, out_ch)

    def forward(self, x):
        x = self.pool(x)
        return self.conv(x)

class Up3d(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.conv = DoubleConv3d(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # 对齐尺寸（仅防止奇偶数导致的差异）
        diffD = skip.size(2) - x.size(2)
        diffH = skip.size(3) - x.size(3)
        diffW = skip.size(4) - x.size(4)
        x = F.pad(x, (0, diffW, 0, diffH, 0, diffD))
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

class UNet3D(nn.Module):
    """
    输入：
      mode='ts':  x (B, T=12, C=2, H, W)
      mode='flat':x (B, C=24, H, W) —— 先 reshape 到 (B,12,2,H,W)
    输出：
      logits (B, num_classes, H, W)，时间维度做平均池化
    """
    def __init__(self, num_classes: int, mode: str = "ts", base: int = 32):
        super().__init__()
        self.mode = mode
        c1, c2, c3 = base, base*2, base*4

        self.enc1 = DoubleConv3d(2, c1)
        self.down2 = Down3d(c1, c2)
        self.down3 = Down3d(c2, c3)

        self.up2 = Up3d(c3, c2, c2)
        self.up1 = Up3d(c2, c1, c1)

        self.out_conv = nn.Conv3d(c1, num_classes, 1)

    def _to_3d(self, x):
        if self.mode == "flat":
            B, C, H, W = x.shape
            T = C // 2
            x = x.view(B, T, 2, H, W)
        # (B,T,2,H,W) -> (B,2,T,H,W)  3DConv: C=2, D=T
        return x.permute(0, 2, 1, 3, 4)

    def forward(self, x):
        x3d = self._to_3d(x)
        e1 = self.enc1(x3d)
        e2 = self.down2(e1)
        e3 = self.down3(e2)

        d2 = self.up2(e3, e2)
        d1 = self.up1(d2, e1)

        logits_3d = self.out_conv(d1)           # (B, num_classes, T, H, W)
        logits = logits_3d.mean(dim=2)          # 时间维平均池化
        return logits