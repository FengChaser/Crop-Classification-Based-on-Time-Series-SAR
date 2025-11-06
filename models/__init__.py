import torch.nn as nn

from .unet_convlstm import UNetConvLSTM
from .unet3d import UNet3D
from .unet2d import UNet2D
from .fpn2d import FPN2D
from .utae_light import UTaeLight

def build_model(name: str, num_classes: int, mode: str = "ts") -> nn.Module:
    name = name.lower()
    if name == "unet_convlstm":
        return UNetConvLSTM(num_classes=num_classes, mode=mode)
    if name == "unet3d":
        return UNet3D(num_classes=num_classes, mode=mode)
    if name == "unet2d":
        return UNet2D(num_classes=num_classes, mode=mode)
    if name == "fpn2d":
        return FPN2D(num_classes=num_classes, mode=mode)
    if name == "utae_light":
        return UTaeLight(num_classes=num_classes, mode=mode)
    raise ValueError(f"Unknown model name: {name}")
