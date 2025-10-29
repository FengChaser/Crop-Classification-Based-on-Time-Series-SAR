"""
make_patches_crop_only.py
--------------------------
在农作物标签 (背景=0, 作物类=1-8) 基础上裁切 128x128 patch。
输出：
  dataset/
    ├─ vv/     train__x_y.npy, val__x_y.npy, ...
    ├─ vh/
    ├─ labels/
    └─ index.csv
"""

import os, math, csv, random
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import rasterio
from rasterio.windows import Window

# ------------------ 路径配置 ------------------
VV_PATH    = "./data/subset_S1A_VV_Stack_Spk_Box.tif"
VH_PATH    = "./data/subset_S1A_VH_Stack_Spk_Box.tif"
LABEL_PATH = "./data/sub_ground_truth_croponly.tif"
OUT_DIR    = "./dataset_crop"

# ------------------ 切片与过滤 ------------------
PATCH  = 128
STRIDE = 96
VALID_RATIO_MIN  = 0.80
NODATA_RATIO_MAX = 0.20
NON_AG_RATIO_MAX = 0.70   # 背景比例最大值（>0.7 跳过）
BASE_KEEP = 0.30          # 基准保留率
ALPHA     = 0.5
MAX_W     = 3.0

GRID_COLS, GRID_ROWS = 6, 4
SPLIT_RATIOS = {"train":0.70, "val":0.15, "test":0.15}
SEED = 42
rng = random.Random(SEED)
np.random.seed(SEED)

# ------------------ 工具函数 ------------------
def ensure_dirs():
    for d in ["vv","vh","labels"]:
        Path(OUT_DIR, d).mkdir(parents=True, exist_ok=True)

def read_label_stats(path):
    with rasterio.open(path) as ds:
        y = ds.read(1)
        vals, cnts = np.unique(y, return_counts=True)
        total = int(cnts.sum())
        dist = {int(v): int(c) for v,c in zip(vals,cnts)}
        return total, dist, ds.meta

def compute_weights(total, dist):
    CLASSES = [1,2,3,4,5,6,7,8]
    freq = {c: dist.get(c,0)/total for c in CLASSES}
    nonzero = [v for v in freq.values() if v>0]
    mean_frac = np.mean(nonzero) if nonzero else 0.0
    weights = {}
    for c in CLASSES:
        f = freq.get(c, 0.0)
        w = (mean_frac / f)**ALPHA if f>0 else MAX_W
        weights[c] = min(MAX_W, max(1.0, w))
    return weights, freq, CLASSES

def spatial_split(W,H):
    cell_w = math.ceil(W/GRID_COLS)
    cell_h = math.ceil(H/GRID_ROWS)
    cells = [(cx,cy) for cy in range(GRID_ROWS) for cx in range(GRID_COLS)]
    rng.shuffle(cells)
    n=len(cells)
    n_train = round(n*SPLIT_RATIOS["train"])
    n_val   = round(n*SPLIT_RATIOS["val"])
    mapping={}
    for i,rc in enumerate(cells):
        mapping[rc] = "train" if i<n_train else ("val" if i<n_train+n_val else "test")
    def assign(x_pix,y_pix):
        cx=min(x_pix//cell_w,GRID_COLS-1)
        cy=min(y_pix//cell_h,GRID_ROWS-1)
        return mapping[(cx,cy)]
    return assign

def tile_iter(W,H):
    y=0
    while y+PATCH<=H:
        x=0
        while x+PATCH<=W:
            yield x,y
            x+=STRIDE
        y+=STRIDE

def filter_patch(lbl):
    total = lbl.size
    nodata = (lbl==0)
    valid_ratio  = (lbl>0).sum()/total
    nodata_ratio = nodata.sum()/total
    non_ag_ratio = nodata_ratio
    if valid_ratio < VALID_RATIO_MIN:  return False,(valid_ratio,nodata_ratio,non_ag_ratio)
    if nodata_ratio > NODATA_RATIO_MAX:return False,(valid_ratio,nodata_ratio,non_ag_ratio)
    if non_ag_ratio > NON_AG_RATIO_MAX:return False,(valid_ratio,nodata_ratio,non_ag_ratio)
    return True,(valid_ratio,nodata_ratio,non_ag_ratio)

def keep_prob(lbl,weights):
    classes = [int(v) for v in np.unique(lbl) if v>0]
    if not classes: return 0.0
    w = max(weights.get(c,1.0) for c in classes)
    return min(1.0, BASE_KEEP*w)

# ------------------ 主函数 ------------------
def main():
    ensure_dirs()
    total,dist,_ = read_label_stats(LABEL_PATH)
    weights,freq,CLASSES = compute_weights(total,dist)
    print("全图像素:",total)
    print("类别比例:",{k:round(freq[k],4) for k in CLASSES})
    print("权重:",{k:round(weights[k],3) for k in CLASSES})

    with rasterio.open(VV_PATH) as vv, \
         rasterio.open(VH_PATH) as vh, \
         rasterio.open(LABEL_PATH) as lb:
        W,H = lb.width,lb.height
        assign = spatial_split(W,H)

        split_cnt = Counter()
        rows=[]
        for x,y in tile_iter(W,H):
            win = Window(x,y,PATCH,PATCH)
            lab = lb.read(1,window=win)
            ok,ratios = filter_patch(lab)
            if not ok: continue
            p_keep = keep_prob(lab,weights)
            if rng.random()>p_keep: continue

            vv_t = vv.read(window=win).astype(np.float32)
            vh_t = vh.read(window=win).astype(np.float32)
            lab_t= lab.astype(np.uint8)

            split = assign(x,y)
            name=f"{split}__{x}_{y}"
            np.save(Path(OUT_DIR,"vv",f"{name}.npy"),vv_t)
            np.save(Path(OUT_DIR,"vh",f"{name}.npy"),vh_t)
            np.save(Path(OUT_DIR,"labels",f"{name}.npy"),lab_t)
            split_cnt[split]+=1

            rows.append({
                "split":split,"x":x,"y":y,
                "valid_ratio":round(ratios[0],3),
                "nodata_ratio":round(ratios[1],3),
                "keep_prob":round(p_keep,3)
            })

    csv_path=Path(OUT_DIR,"index.csv")
    with open(csv_path,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader();w.writerows(rows)
    print("输出完成。各集样本数：",dict(split_cnt))
    print("索引文件:",csv_path)

if __name__=="__main__":
    main()
