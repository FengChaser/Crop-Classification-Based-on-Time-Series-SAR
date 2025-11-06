# train.py
import argparse, os, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import torch.optim as optim
#scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
from torch.optim.lr_scheduler import MultiStepLR

from datasets.timeseries import SARTimeSeriesDataset
from models import build_model
from utils.losses import make_ce_loss
from utils.metrics import SegMeter
from utils.plotting import save_training_curves
'''接着训练的话- 现在已支持从检查点续训：新增 --resume 参数，并在保存时包含 scheduler 状态，保证学习率调度连续。
- 训练循环会从检查点里的 epoch+1 接续。
如何使用
- 从最后一次训练点续训（推荐用 last.pth ）：
  - python .\train.py --resume .\outputs\last.pth
- 如果你想从最佳点继续（也可以，但可能不是最近的优化器/调度器状态）：
  - python .\train.py --batch_size 24 --resume .\outputs\best.pth
- 如需延长总训练周期，例如继续到 120 epoch：
  - python .\train.py --resume .\outputs\last.pth --epochs 120'''



def parse_args():
    ap = argparse.ArgumentParser("Time-series SAR Segmentation - Train")
    ap.add_argument("--data_root", type=str, default="./dataset")
    ap.add_argument("--model", type=str, default="unet_convlstm")
    ap.add_argument("--mode", type=str, default="ts", choices=["ts","flat"])
    ap.add_argument("--num_classes", type=int, default=12, help="包含背景/非农时的类别总数；如果只有作物类，请设为最大类ID+1")
    ap.add_argument("--ignore_index", type=int, default=-1, help="若要忽略背景设0；若不忽略，传-1")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=str, default="./outputs")
    ap.add_argument("--resume", type=str, default="", help="checkpoint 路径(.pth)，用于续训")
    return ap.parse_args()

def main():
    args = parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    run_dir = Path(args.out) / f"{args.model}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_set = SARTimeSeriesDataset(args.data_root, split="train", mode=args.mode,
                                     ignore_index=(args.ignore_index if args.ignore_index>=0 else None))
    val_set   = SARTimeSeriesDataset(args.data_root, split="val", mode=args.mode,
                                     ignore_index=(args.ignore_index if args.ignore_index>=0 else None))

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=True)

    model = build_model(args.model, num_classes=args.num_classes, mode=args.mode).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = MultiStepLR(optimizer, milestones=[30,60,80,100], gamma=0.5)
    #  scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler()

    # 续训：若提供 --resume，加载模型/优化器/调度器状态
    start_epoch = 1
    if args.resume:
        ckpt_path = Path(args.resume)
        assert ckpt_path.exists(), f"resume checkpoint not found: {ckpt_path}"
        ckpt = torch.load(ckpt_path, map_location=device)
        state_dict = ckpt.get("state_dict", ckpt.get("model", None))
        if state_dict is not None:
            model.load_state_dict(state_dict)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt and scheduler is not None and ckpt["scheduler"] is not None:
            try:
                scheduler.load_state_dict(ckpt["scheduler"])
            except Exception:
                pass
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"↳ resume from {ckpt_path}, start_epoch={start_epoch}")

        # 强制覆盖学习率为命令行传入的 --lr
        for g in optimizer.param_groups:
            g["lr"] = args.lr
    # 损失
    ce_loss = make_ce_loss(
        ignore_index=(args.ignore_index if args.ignore_index>=0 else None),
        class_weights=None  # 如需权重可在此处传入 list
    )

    best_miou = -1.0
    history = {"train_loss": [], "val_loss": [], "mIoU": [], "pixel_acc": [], "macro_f1": []}
    for epoch in range(start_epoch, args.epochs+1):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast():
                logits = model(x)
                loss = ce_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        scheduler.step()
        train_loss = running_loss / max(1, len(train_loader))

        # 验证（累计val_loss）
        model.eval()
        meter = SegMeter(num_classes=args.num_classes,
                         ignore_index=(args.ignore_index if args.ignore_index>=0 else None))
        val_running_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with autocast():
                    logits = model(x)
                    val_running_loss += ce_loss(logits, y).item()
                pred = torch.argmax(logits, dim=1)
                meter.update(y, pred)
        val_loss = val_running_loss / max(1, len(val_loader))

        stat = meter.summary(exclude=[args.ignore_index] if args.ignore_index>=0 else None)
        miou = stat["mIoU"]; pa = stat["pixel_acc"]; f1 = stat["macro_f1"]
        dt = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"[Epoch {epoch:03d}] lr={current_lr:.2e}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  mIoU={miou:.4f}  PA={pa:.4f}  F1={f1:.4f}  t={dt:.1f}s")

        # 记录历史并每10个周期保存一次训练曲线
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["mIoU"].append(miou)
        history["pixel_acc"].append(pa)
        history["macro_f1"].append(f1)
        if epoch % 10 == 0:
            save_training_curves(history, run_dir, epoch)
        

        # 保存
        ckpt_last = run_dir / "last.pth"
        torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": (scheduler.state_dict() if scheduler is not None else None)}, ckpt_last)

        if miou > best_miou:
            best_miou = miou
            ckpt_best = run_dir / "best.pth"
            torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": (scheduler.state_dict() if scheduler is not None else None)}, ckpt_best)
            print(f"  ↳ ✅ new best mIoU={miou:.4f}, saved: {ckpt_best}")

    print("Done. Best mIoU:", best_miou)

if __name__ == "__main__":
    main()
