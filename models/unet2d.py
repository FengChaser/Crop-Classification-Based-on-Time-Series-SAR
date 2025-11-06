import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv2d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)

class Down2d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv2d(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))

class Up2d(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv2d(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        diffH = skip.size(2) - x.size(2)
        diffW = skip.size(3) - x.size(3)
        x = F.pad(x, (0, diffW, 0, diffH))
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

class UNet2D(nn.Module):
    """
    输入：
      mode='ts':  x (B,12,2,H,W) —— 先展平为 (B,24,H,W)
      mode='flat':x (B,24,H,W)
    """
    def __init__(self, num_classes: int, mode: str = "ts", base: int = 32):
        super().__init__()
        self.mode = mode
        in_ch = 24  # 展平为 24 通道
        c1, c2, c3, c4 = base, base*2, base*4, base*8

        self.enc1 = DoubleConv2d(in_ch, c1)
        self.down2 = Down2d(c1, c2)
        self.down3 = Down2d(c2, c3)
        self.down4 = Down2d(c3, c4)

        self.up3 = Up2d(c4, c3, c3)
        self.up2 = Up2d(c3, c2, c2)
        self.up1 = Up2d(c2, c1, c1)

        self.out_conv = nn.Conv2d(c1, num_classes, 1)

    def _to_2d(self, x):
        if self.mode == "ts":
            # (B,T=12,2,H,W) → (B,24,H,W)
            B, T, C, H, W = x.shape
            x = x.view(B, T * C, H, W)
        return x

    def forward(self, x):
        x2d = self._to_2d(x)
        e1 = self.enc1(x2d)
        e2 = self.down2(e1)
        e3 = self.down3(e2)
        e4 = self.down4(e3)

        d3 = self.up3(e4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)

        logits = self.out_conv(d1)
        return logits