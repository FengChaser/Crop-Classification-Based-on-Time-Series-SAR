# models/__init__.py
from .unet_convlstm import UNetConvLSTM

def build_model(name: str, num_classes: int, mode: str):
    if name.lower() == "unet_convlstm":
        return UNetConvLSTM(num_classes=num_classes, mode=mode, base=32)
    raise ValueError(f"Unknown model: {name}")
