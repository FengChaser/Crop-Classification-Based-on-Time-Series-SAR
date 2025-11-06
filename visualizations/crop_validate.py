"""
Crop a pixel block from VH/VV GeoTIFF stacks, run inference with a trained
model, and visualize Ground Truth vs Prediction.

Usage (example):
  python visualizations/crop_validate.py \
    --weights outputs/best.pth \
    --label_tif data/sub_ground_truth_shifted.tif \
    --vh_tif    data/subset_S1A_VH_Stack_Spk_Box.tif \
    --vv_tif    data/subset_S1A_VV_Stack_Spk_Box.tif \
    --y0 2000 --y1 4000 --x0 7500 --x1 10000 \
    --num_classes 12 --mode ts --ignore_index -1

All outputs are saved into the visualizations/ folder.
"""

# Ensure project root is importable when running this script directly
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

from models import build_model
from utils.metrics import SegMeter
import rasterio
from rasterio.windows import Window


def _try_read_tif(path: str) -> np.ndarray:
    """Read a (bands, H, W) array from GeoTIFF using rasterio or tifffile.
    Returns float32 for VH/VV, uint8 for labels (caller may cast).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"TIFF not found: {p}")
    # Prefer rasterio for geotiff; fallback to tifffile
    try:
        import rasterio
        with rasterio.open(p) as ds:
            arr = ds.read()  # (bands, H, W)
            return arr
    except Exception:
        try:
            import tifffile as tiff
        except Exception as e:
            raise RuntimeError(
                "Need rasterio or tifffile to read TIFFs.") from e
        arr = tiff.imread(str(p))
        # tifffile may return (H,W) for single band or (bands,H,W) for multi
        if arr.ndim == 2:
            arr = arr[None, ...]
        elif arr.ndim == 3:
            # Common layouts: (H,W,bands) or (bands,H,W)
            if arr.shape[2] <= 64 and arr.shape[0] > 64 and arr.shape[1] > 64:
                # assume (H,W,bands) → transpose to (bands,H,W)
                arr = arr.transpose(2, 0, 1)
        else:
            raise ValueError(f"Unexpected TIFF array shape: {arr.shape}")
        return arr


def normalize_ts(x: np.ndarray) -> np.ndarray:
    """Channel-wise zero-mean unit-std normalization.
    x: (T,2,H,W) float32
    """
    T, C, H, W = x.shape
    xc = x.reshape(T * C, H, W)
    eps = 1e-6
    for i in range(T * C):
        mu = np.nanmean(xc[i])
        std = np.nanstd(xc[i]) + eps
        xc[i] = (xc[i] - mu) / std
    return xc.reshape(T, C, H, W)


def _starts(start: int, end: int, size: int, stride: int):
    """Generate tile start positions to fully cover [start, end)."""
    pos = []
    p = start
    while p + size <= end:
        pos.append(p)
        p += stride
    if not pos or pos[-1] != end - size:
        pos.append(max(start, end - size))
    # remove potential duplicates and sort
    return sorted(set(pos))


def predict_crop_streaming(model: torch.nn.Module,
                           ds_vv: rasterio.io.DatasetReader,
                           ds_vh: rasterio.io.DatasetReader,
                           y0: int, y1: int, x0: int, x1: int,
                           patch: int, stride: int,
                           num_classes: int,
                           device: str) -> np.ndarray:
    """Stream tiles from GeoTIFFs to avoid loading full arrays.
    Returns predicted labels for the crop window (Hc, Wc).
    """
    Hc, Wc = (y1 - y0), (x1 - x0)
    accum = np.zeros((num_classes, Hc, Wc), dtype=np.float32)
    count = np.zeros((Hc, Wc), dtype=np.float32)

    ys = _starts(y0, y1, patch, stride)
    xs = _starts(x0, x1, patch, stride)

    for y in ys:
        for x in xs:
            win = Window(x, y, patch, patch)
            vv_p = ds_vv.read(window=win).astype(np.float32)  # (T,P,P)
            vh_p = ds_vh.read(window=win).astype(np.float32)  # (T,P,P)
            x_ts = np.stack([vv_p, vh_p], axis=1)            # (T,2,P,P)
            x_ts = normalize_ts(x_ts)
            t = torch.from_numpy(x_ts).unsqueeze(0).to(device)  # (1,T,2,P,P)
            with torch.no_grad():
                logits = model(t)[0].float().cpu().numpy()      # (C,P,P)
            yy, xx = (y - y0), (x - x0)
            accum[:, yy:yy + patch, xx:xx + patch] += logits
            count[yy:yy + patch, xx:xx + patch] += 1.0

    accum /= np.maximum(count, 1e-6)
    pred = np.argmax(accum, axis=0).astype(np.uint8)
    return pred


def plot_gt_pred(gt: np.ndarray, pred: np.ndarray, num_classes: int, save_path: Path,
                 x0: int, x1: int, y0: int, y1: int, pixel_axes=True):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    cmap = plt.get_cmap('tab20')
    im0 = axes[0].imshow(gt, cmap=cmap, vmin=0, vmax=num_classes - 1)
    axes[0].set_title('Ground Truth')
    im1 = axes[1].imshow(pred, cmap=cmap, vmin=0, vmax=num_classes - 1)
    axes[1].set_title('Prediction')
    if pixel_axes:
        axes[0].set_xlabel('X 像素 (列)')
        axes[0].set_ylabel('Y 像素 (行)')
        axes[1].set_xlabel('X 像素 (列)')
    cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.9)
    cbar.set_label('类别索引')
    fig.suptitle(f"Crop [{y0}:{y1}, {x0}:{x1}]")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser('Crop validate & visualize')
    ap.add_argument('--weights', type=str, default='./outputs/unet_convlstm_20251105-124622/best.pth')
    ap.add_argument('--model', type=str, default='unet_convlstm')
    ap.add_argument('--mode', type=str, default='ts', choices=['ts', 'flat'])
    ap.add_argument('--num_classes', type=int, default=12)
    ap.add_argument('--ignore_index', type=int, default=-1)
    ap.add_argument('--label_tif', type=str, default='data/sub_ground_truth_shifted.tif')
    ap.add_argument('--vh_tif', type=str, default='data/subset_S1A_VH_Stack_Spk_Box.tif')
    ap.add_argument('--vv_tif', type=str, default='data/subset_S1A_VV_Stack_Spk_Box.tif')
    ap.add_argument('--y0', type=int, default=6000)
    ap.add_argument('--y1', type=int, default=7000)
    ap.add_argument('--x0', type=int, default=16000)
    ap.add_argument('--x1', type=int, default=17000)
    ap.add_argument('--patch', type=int, default=128, help='tile patch size')
    ap.add_argument('--stride', type=int, default=96, help='sliding stride')
    ap.add_argument('--outdir', type=str, default='./visualizations')
    ap.add_argument('--save_tif', action='store_true', default=True, help='save georeferenced GeoTIFF of prediction')
    ap.add_argument('--no_save_tif', dest='save_tif', action='store_false', help='disable saving GeoTIFF')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Open datasets and validate transforms
    with rasterio.open(args.vv_tif) as ds_vv, \
         rasterio.open(args.vh_tif) as ds_vh, \
         rasterio.open(args.label_tif) as ds_lb:

        assert ds_vv.width == ds_vh.width == ds_lb.width
        assert ds_vv.height == ds_vh.height == ds_lb.height

        def _transforms_close(a, b, tol=1e-6):
            return np.allclose(tuple(a), tuple(b), atol=tol)

        if not (_transforms_close(ds_vv.transform, ds_vh.transform) and
                _transforms_close(ds_vv.transform, ds_lb.transform)):
            raise AssertionError('Transforms not aligned')

        Hc, Wc = (args.y1 - args.y0), (args.x1 - args.x0)
        crop_win = Window(args.x0, args.y0, Wc, Hc)
        gt_c = ds_lb.read(1, window=crop_win).astype(np.uint8)

        # Build & load model
        model = build_model(args.model, num_classes=args.num_classes, mode=args.mode).to(device)
        ckpt = torch.load(args.weights, map_location=device)
        state_dict = ckpt.get('state_dict', ckpt)
        model.load_state_dict(state_dict)
        model.eval()

        # Predict by streaming tiles
        pred = predict_crop_streaming(model, ds_vv, ds_vh,
                                      args.y0, args.y1, args.x0, args.x1,
                                      args.patch, args.stride,
                                      args.num_classes,
                                      device)

        # Metrics
        meter = SegMeter(num_classes=args.num_classes,
                         ignore_index=(args.ignore_index if args.ignore_index >= 0 else None))
        meter.update(torch.from_numpy(gt_c), torch.from_numpy(pred))
        stat = meter.summary(exclude=[args.ignore_index] if args.ignore_index >= 0 else None)

        # Save visualization
        outdir = Path(args.outdir)
        png = outdir / f"crop_y{args.y0}-{args.y1}_x{args.x0}-{args.x1}.png"
        plot_gt_pred(gt_c, pred, args.num_classes, png, args.x0, args.x1, args.y0, args.y1)

        # Optionally save GeoTIFF with georeferencing
        if args.save_tif:
            profile = ds_lb.profile.copy()
            profile.update({
                'height': Hc,
                'width': Wc,
                'count': 1,
                'dtype': 'uint8',
                'transform': rasterio.windows.transform(crop_win, ds_lb.transform)
            })
            tif_path = outdir / f"pred_crop_y{args.y0}-{args.y1}_x{args.x0}-{args.x1}.tif"
            outdir.mkdir(parents=True, exist_ok=True)
            with rasterio.open(tif_path, 'w', **profile) as dst:
                dst.write(pred, 1)
            print(f"saved: {tif_path}")

        # Minimal terminal info
        print(f"mIoU={stat['mIoU']:.4f}  pixel_acc={stat['pixel_acc']:.4f}  macro_f1={stat['macro_f1']:.4f}")
        print(f"saved: {png}")


if __name__ == '__main__':
    main()