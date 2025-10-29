"""
make_crop_only_label.py
--------------------------------
功能：
1️⃣ 读取原始标签 sub_ground_truth.tif；
2️⃣ 把非农类别 {5,7,9,11} 合并为 0（背景）；
3️⃣ 输出新的标签 sub_ground_truth_croponly.tif；
4️⃣ 生成彩色可视化图 crop_label_colored.png；
5️⃣ 按类别名称打印像素统计。
--------------------------------
类别与颜色映射：

 0 背景（白色）
 1 柑橘及亚热带作物（橙色）
 2 落叶果树及坚果（黄色）
 3 大田作物（浅绿色）
 4 谷物及干草作物（深绿色）
 5 牧草/牧场（青色）
 6 蔬菜/苗圃/浆果（粉色）
 7 葡萄园（紫色）
 8 幼龄多年生作物（棕色）
"""

import rasterio
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from pathlib import Path

# ---------------- 路径 ----------------
in_path  = Path("./data/sub_ground_truth.tif")
out_path = Path("./data/sub_ground_truth_croponly.tif")
vis_path = Path("./data/sub_ground_truth_croponly_colored.png")

# ---------------- 类别映射 ----------------
# 原始→新标签映射
non_ag_to_zero = {5,7,9,11}

class_names = {
    0: "背景",
    1: "柑橘及亚热带作物",
    2: "落叶果树及坚果",
    3: "大田作物",
    4: "谷物及干草作物",
    5: "牧草/牧场",
    6: "蔬菜/苗圃/浆果",
    7: "葡萄园",
    8: "幼龄多年生作物",
}

# 每个类别对应颜色 (R,G,B)
colors = [
    (1.0, 1.0, 1.0),      # 0 背景 白色
    (1.0, 0.6, 0.0),      # 1 柑橘 橙色
    (1.0, 1.0, 0.2),      # 2 落叶果树 黄色
    (0.6, 1.0, 0.6),      # 3 大田作物 浅绿色
    (0.0, 0.5, 0.0),      # 4 谷物 深绿色
    (0.0, 1.0, 1.0),      # 5 牧草 青色
    (1.0, 0.6, 0.8),      # 6 蔬菜 粉色
    (0.7, 0.4, 1.0),      # 7 葡萄园 紫色
    (0.6, 0.4, 0.2),      # 8 幼龄多年生 棕色
]
cmap = ListedColormap(colors)

# ---------------- 读取与重编码 ----------------
with rasterio.open(in_path) as src:
    lbl = src.read(1)
    meta = src.meta.copy()

# 把非农类 → 0
lbl[np.isin(lbl, list(non_ag_to_zero))] = 0

# 确保 dtype 与 nodata
meta.update(dtype="uint8", nodata=0)

# ---------------- 写出新标签 ----------------
out_path.parent.mkdir(parents=True, exist_ok=True)
with rasterio.open(out_path, "w", **meta) as dst:
    dst.write(lbl.astype(np.uint8), 1)

print(f"✅ 已生成农作物专用标签文件: {out_path}")

# ---------------- 统计每类像素 ----------------
vals, cnts = np.unique(lbl, return_counts=True)
total = cnts.sum()
print("\n标签像素统计（含背景0）:")
for v, c in zip(vals, cnts):
    name = class_names.get(int(v), f"未知类{v}")
    print(f"  类别 {v:>2}: {name:<10s} 像素={c:>10,d}  占比={c/total*100:6.2f}%")

# ---------------- 彩色可视化 ----------------
plt.figure(figsize=(12,8))
plt.imshow(lbl, cmap=cmap, interpolation='nearest')
plt.title("农作物真值彩色图 (背景=白)")
plt.axis('off')

# 构造图例
import matplotlib.patches as mpatches
patches = [mpatches.Patch(color=colors[i], label=f"{i}: {class_names[i]}")
           for i in range(len(class_names))]
plt.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.savefig(vis_path, dpi=300, bbox_inches='tight')
plt.show()

print(f"🎨 已保存彩色可视化图: {vis_path}")
