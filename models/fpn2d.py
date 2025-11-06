import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_bn_relu(in_ch, out_ch, k=3, s=1, p=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )

class FPN2D(nn.Module):
    """
    输入：
      mode='ts':  (B,12,2,H,W) —— 先展平为 (B,24,H,W)
      mode='flat':(B,24,H,W)
    结构：
      简化版 FPN：C1(1/2), C2(1/4), C3(1/8)，顶下融合得到 P1，输出语义 logits
    """
    def __init__(self, num_classes: int, mode: str = "ts", base: int = 32):
        super().__init__()
        self.mode = mode
        in_ch = 24

        # Backbone
        self.c1 = nn.Sequential(
            conv_bn_relu(in_ch, base),
            conv_bn_relu(base, base),
        )
        self.c2 = nn.Sequential(
            conv_bn_relu(base, base*2, s=2),  # downsample
            conv_bn_relu(base*2, base*2),
        )
        self.c3 = nn.Sequential(
            conv_bn_relu(base*2, base*4, s=2),  # downsample
            conv_bn_relu(base*4, base*4),
        )

        # Lateral 1x1
        self.lat_c3 = nn.Conv2d(base*4, base, 1)
        self.lat_c2 = nn.Conv2d(base*2, base, 1)
        self.lat_c1 = nn.Conv2d(base, base, 1)

        # Smooth
        self.smooth_p2 = conv_bn_relu(base, base)
        self.smooth_p1 = conv_bn_relu(base, base)

        # Head
        self.head = nn.Sequential(
            conv_bn_relu(base, base),
            nn.Conv2d(base, num_classes, 1),
        )

    def _to_2d(self, x):
        if self.mode == "ts":
            B, T, C, H, W = x.shape
            x = x.view(B, T * C, H, W)
        return x

    def forward(self, x):
        x = self._to_2d(x)
        c1 = self.c1(x)              # (B, base, H, W)
        c2 = self.c2(c1)             # (B, 2b, H/2, W/2)
        c3 = self.c3(c2)             # (B, 4b, H/4, W/4)

        p3 = self.lat_c3(c3)         # (B, b, H/4, W/4)
        p2 = self.lat_c2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")
        p2 = self.smooth_p2(p2)
        p1 = self.lat_c1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="nearest")
        p1 = self.smooth_p1(p1)

        logits = self.head(p1)       # (B, num_classes, H, W)
        return logits