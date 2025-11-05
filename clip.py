import os, math, csv, random
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import rasterio
from rasterio.windows import Window

# ------------- 路径 -------------
VV_PATH    = r"./data/subset_S1A_VV_Stack_Spk_Box.tif"
VH_PATH    = r"./data/subset_S1A_VH_Stack_Spk_Box.tif"
LABEL_PATH = r"./data/sub_ground_truth_shifted.tif"
OUT_DIR    = r"./dataset"

# ------------- 切片参数 -------------
PATCH  = 128
STRIDE = 96             # 25% 重叠
SEED   = 42
rng = random.Random(SEED)
np.random.seed(SEED)

# ------------- 覆盖率策略 -------------
COVERAGE_CORE = 0.90    # ≥必留
COVERAGE_MIN  = 0.80    # <丢弃
P_KEEP_EDGE   = 0.35    # 之间按概率保留

# ------------- 稀有类放大（忽略背景=0） -------------
ALPHA = 0.5
W_MAX = 3.0

# ------------- 空间耦合划分（同域泄漏） -------------
GRID_COLS, GRID_ROWS = 16, 10
SPLIT_RATIOS = {"train":0.70, "val":0.15, "test":0.15}

def ensure_dirs():
    Path(OUT_DIR, "vv").mkdir(parents=True, exist_ok=True)
    Path(OUT_DIR, "vh").mkdir(parents=True, exist_ok=True)
    Path(OUT_DIR, "labels").mkdir(parents=True, exist_ok=True)

def tile_iter(width, height, patch=PATCH, stride=STRIDE):
    y = 0
    while y + patch <= height:
        x = 0
        while x + patch <= width:
            yield x, y
            x += stride
        y += stride

def read_global_freq(label_path):
    """统计各类像素占比（仅 label>0 的作物类；忽略背景=0）。"""
    freq = Counter()
    total_labeled = 0
    with rasterio.open(label_path) as ds:
        try:
            bh, bw = ds.block_shapes[0]
        except Exception:
            bw, bh = 1024, 1024
        for y in range(0, ds.height, bh):
            h = min(bh, ds.height - y)
            for x in range(0, ds.width, bw):
                w = min(bw, ds.width - x)
                win = Window(x, y, w, h)
                a = ds.read(1, window=win)
                m = (a > 0)
                vals, cnts = np.unique(a[m], return_counts=True)
                for v, c in zip(vals, cnts):
                    freq[int(v)] += int(c)
                total_labeled += int(m.sum())
    frac = {k: (v / total_labeled) for k, v in freq.items()} if total_labeled > 0 else {}
    if frac:
        mean_frac = np.mean(list(frac.values()))
    else:
        mean_frac = 0.0
    weights = {}
    for k, f in frac.items():
        if f <= 0: w = W_MAX
        else:
            w = (mean_frac / f) ** ALPHA
            w = max(1.0, min(W_MAX, w))
        weights[k] = w
    return freq, frac, weights

def per_cell_split_assignment(coords, ratios, rng):
    """
    在单个格子内部给 coords（list of dict，至少：{'x','y'}）分配 train/val/test。
    保证：若该格子样本数 >= 3，则三个 split 至少各 1 个。
    """
    n = len(coords)
    rng.shuffle(coords)
    if n == 0:
        return []

    # 目标数量（整数）
    n_train = int(n * ratios["train"])
    n_val   = int(n * ratios["val"])
    n_test  = n - n_train - n_val

    # 至少保证 1-1-1（当 n>=3）
    if n >= 3:
        if n_train == 0: n_train = 1
        if n_val   == 0: n_val   = 1
        if n_test  == 0: n_test  = 1
        # 如果总和超了，优先从 train 减，再从最大的那个减
        while n_train + n_val + n_test > n:
            if n_train > 1: n_train -= 1
            elif n_val > 1: n_val -= 1
            else: n_test -= 1

    # n=1 或 n=2 时，尽量覆盖 train/val
    if n == 1:
        n_train, n_val, n_test = 1, 0, 0
    elif n == 2:
        n_train, n_val, n_test = 1, 1, 0

    # 分配
    out = []
    idx = 0
    for _ in range(n_train):
        coords[idx]["split"] = "train"; out.append(coords[idx]); idx += 1
    for _ in range(n_val):
        if idx < n:
            coords[idx]["split"] = "val"; out.append(coords[idx]); idx += 1
    for _ in range(n_test):
        if idx < n:
            coords[idx]["split"] = "test"; out.append(coords[idx]); idx += 1
    # 余下（极端四舍五入导致）全部给 train
    while idx < n:
        coords[idx]["split"] = "train"; out.append(coords[idx]); idx += 1
    return out

def main():
    ensure_dirs()

    # —— 全图类别分布（不含背景=0） ——
    freq, frac, w_cls = read_global_freq(LABEL_PATH)
    print("[Global] class frac (label>0):", {k: round(v,4) for k,v in frac.items()})
    print("[Global] class weights:", {k: round(v,3) for k,v in w_cls.items()})

    with rasterio.open(VV_PATH) as ds_vv, \
         rasterio.open(VH_PATH) as ds_vh, \
         rasterio.open(LABEL_PATH) as ds_lb:

        assert ds_vv.width == ds_vh.width == ds_lb.width
        assert ds_vv.height == ds_vh.height == ds_lb.height

        # 允许微小浮点差异的空间变换一致性检查
        def _transforms_close(a, b, tol=1e-6):
            return np.allclose(tuple(a), tuple(b), atol=tol)

        if not (_transforms_close(ds_vv.transform, ds_vh.transform) and
                _transforms_close(ds_vv.transform, ds_lb.transform)):
            raise AssertionError("Transforms not aligned; check CRS/resolution/origin")

        W, H = ds_lb.width, ds_lb.height

        # 计算网格大小（像素）
        cell_w = math.ceil(W / GRID_COLS)
        cell_h = math.ceil(H / GRID_ROWS)

        # 第一阶段：收集每个网格内“被保留”的 patch（仅存坐标与元信息）
        cell_tiles = defaultdict(list)  # (cx,cy) -> list of dict(x,y,coverage,p_keep)
        for y in range(0, H - PATCH + 1, STRIDE):
            for x in range(0, W - PATCH + 1, STRIDE):
                win = Window(x, y, PATCH, PATCH)
                lab = ds_lb.read(1, window=win).astype(np.uint16, copy=False)

                coverage = (lab > 0).mean()
                if coverage < COVERAGE_MIN:
                    continue

                if coverage >= COVERAGE_CORE:
                    p = 1.0
                else:
                    p = P_KEEP_EDGE
                    present = [int(v) for v in np.unique(lab) if v > 0]
                    if present:
                        w_boost = max(w_cls.get(c, 1.0) for c in present)
                        p = min(1.0, p * w_boost)

                if rng.random() > p:
                    continue

                cx = min(x // cell_w, GRID_COLS - 1)
                cy = min(y // cell_h, GRID_ROWS - 1)
                cell_tiles[(cx, cy)].append({
                    "x": x, "y": y,
                    "coverage": float(coverage),
                    "keep_prob": float(p),
                    "cell": (int(cx), int(cy))
                })

        # 第二阶段：在每个网格内做 70/15/15 的空间耦合划分
        assignments = []
        for cell, coords in cell_tiles.items():
            assigned = per_cell_split_assignment(coords, SPLIT_RATIOS, rng)
            assignments.extend(assigned)

        # 第三阶段：实际读取 VV/VH/Label 并保存
        per_split = Counter()
        per_class_pixels = defaultdict(int)
        rows = []

        for it in assignments:
            x, y = it["x"], it["y"]
            split = it["split"]
            win = Window(x, y, PATCH, PATCH)

            vv = ds_vv.read(window=win).astype(np.float32)  # (12,128,128)
            vh = ds_vh.read(window=win).astype(np.float32)  # (12,128,128)
            lab_u8 = ds_lb.read(1, window=win).astype(np.uint8)

            name = f"{x}_{y}"
            np.save(Path(OUT_DIR, "vv",     f"{split}__{name}.npy"), vv)
            np.save(Path(OUT_DIR, "vh",     f"{split}__{name}.npy"), vh)
            np.save(Path(OUT_DIR, "labels", f"{split}__{name}.npy"), lab_u8)

            per_split[split] += 1
            vals, cnts = np.unique(lab_u8[lab_u8 > 0], return_counts=True)
            for v, c in zip(vals, cnts):
                per_class_pixels[int(v)] += int(c)

            rows.append({
                "name": name, "split": split, "x": x, "y": y,
                "cell_cx": it["cell"][0], "cell_cy": it["cell"][1],
                "coverage": round(it["coverage"],4),
                "keep_prob": round(it["keep_prob"],3)
            })

    # 写索引 CSV
    idx_csv = Path(OUT_DIR, "index.csv")
    with open(idx_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "name","split","x","y","cell_cx","cell_cy","coverage","keep_prob"
        ])
        w.writeheader(); w.writerows(rows)

    print("\n[Done] per split (global):", dict(per_split))
    print("[Done] per-class pixels (labels>0):",
          {k: per_class_pixels.get(k,0) for k in sorted(per_class_pixels)})
    print("[Done] index csv:", idx_csv)

if __name__ == "__main__":
    main()
