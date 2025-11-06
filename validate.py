# validate.py
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

from datasets.timeseries import SARTimeSeriesDataset
from models import build_model
from utils.metrics import SegMeter

def parse_args():
    ap = argparse.ArgumentParser("Time-series SAR Segmentation - Validate")
    ap.add_argument("--data_root", type=str, default="./dataset")
    ap.add_argument("--model", type=str, default="unet_convlstm")
    ap.add_argument("--mode", type=str, default="ts", choices=["ts","flat"])
    ap.add_argument("--num_classes", type=int, default=12)
    ap.add_argument("--ignore_index", type=int, default=-1)
    ap.add_argument("--split", type=str, default="test", choices=["val","test"])
    ap.add_argument("--weights", type=str, default="./outputs/best.pth")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    return ap.parse_args()

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = SARTimeSeriesDataset(args.data_root, split=args.split, mode=args.mode,
                              ignore_index=(args.ignore_index if args.ignore_index>=0 else None))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    model = build_model(args.model, num_classes=args.num_classes, mode=args.mode).to(device)
    ckpt = torch.load(args.weights, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    meter = SegMeter(num_classes=args.num_classes,
                     ignore_index=(args.ignore_index if args.ignore_index>=0 else None))
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with autocast():
                logits = model(x)
            pred = torch.argmax(logits, dim=1)
            meter.update(y, pred)

    stat = meter.summary(exclude=[args.ignore_index] if args.ignore_index>=0 else None)
    print("== Eval on", args.split, "==")
    print("mIoU:", stat["mIoU"], "  pixel_acc:", stat["pixel_acc"])
    print("IoU per class:", stat["IoU_per_class"])
    print("PA per class:", stat.get("PA_per_class"))  # 每类像素准确率/召回
    print("F1 per class:", stat["F1_per_class"])

if __name__ == "__main__":
    main()
