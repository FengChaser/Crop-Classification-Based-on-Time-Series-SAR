# Crop-Classification-Based-on-Time-Series-SAR

基于时间序列 Sentinel-1 SAR 的农作物分类项目。通过将 VV/VH 两个极化在 12 个时相（共 24 通道）输入到语义分割模型，实现 9 类农作物的像素级识别与评估。

## 项目简介

本项目围绕“从原始 SAR 与地物标签到可训练补丁（patch），再到模型训练与评估”的完整流程搭建：
- 数据处理：生成仅农作物标签、切片成 128×128 的训练样本、可选标签重映射与统计。
- 模型训练：提供 U-Net 及其变体（含 ConvLSTM）的训练脚本与可视化。
- 模型评估：输出混淆矩阵、类别指标、样本可视化等结果。

## 主要特性

- 24 通道输入（VV/VH × 12 时相），适配时间序列特征。
- 9 类像素级语义分割标签（含背景）。
- 完整的数据处理管线与评估可视化工具。
- 训练过程自动保存最佳模型与训练历史。

## 环境安装

```bash
pip install torch torchvision numpy matplotlib seaborn scikit-learn pandas rasterio tqdm
```
建议使用支持 CUDA 的 PyTorch 环境以加速训练与评估。

## 数据准备

将原始数据放置到 `./data/` 目录（文件名示例与脚本默认一致）：
- `./data/sub_ground_truth.tif`：原始标签栅格。
- `./data/subset_S1A_VV_Stack_Spk_Box.tif`：VV 极化 12 时相栅格栈。
- `./data/subset_S1A_VH_Stack_Spk_Box.tif`：VH 极化 12 时相栅格栈。

1) 生成“仅农作物”标签（将非农类合并为 0）：
```bash
python scripts/data_processing/make_crop_only_label.py
```
输出：`./data/sub_ground_truth_croponly.tif` 与彩色可视化 PNG。

2) 裁切 128×128 patch 并按空间网格划分 train/val/test（默认输出到 `./dataset_crop`）：
```bash
python scripts/data_processing/make_patches_crop_only.py
```
输出结构：
```
dataset_crop/
  ├─ vv/       # VV patch，命名：train__x_y.npy / val__x_y.npy / ...
  ├─ vh/       # VH patch
  ├─ labels/   # 标签 patch（0-8）
  └─ index.csv # 每个 patch 的基本信息与分割标记
```

可选）标签重映射与分布分析：
```bash
python scripts/data_processing/remap_labels.py
```
该脚本用于将不连续标签值映射为连续值（0-8），并验证与统计分布；当前数据流程已默认生成连续标签，可作为参考。

## 快速开始

训练（U-Net）：
```bash
python scripts/training/train_unet.py
```

或使用改进/变体训练脚本：
```bash
python scripts/training/train_unet_improved.py
python scripts/training/train_conv_lstm.py
```

评估：
```bash
python scripts/evaluation/evaluate_model.py
```
评估脚本默认从 `./checkpoints/best_model.pth` 加载模型，并使用 `./dataset_crop` 作为测试集路径，可在脚本中的 `config` 字典中修改。

## 输入与标签格式

- 输入张量：`[batch, 24, 128, 128]`（VV 12 时相 + VH 12 时相）。
- 标签张量：`[batch, 128, 128]`（9 类，值域 0-8）。
- 类别名称：背景、柑橘、落叶果树、大田作物、谷物、牧草、蔬菜、葡萄园、幼龄多年生。

## 输出目录

- `checkpoints/`：训练得到的模型权重与曲线
  - `best_model.pth`：最佳权重
  - `training_history.png` / `training_history.txt`：训练曲线与日志
- `evaluation_results/`：评估期生成的混淆矩阵、类别指标柱状图、样本预测可视化等

## 评估指标

项目内置以下指标的计算与可视化：
- `Pixel Accuracy`：像素整体准确率。
- `mIoU`：平均交并比（`utils/metrics.py`）。
- `Macro F1`：宏平均 F1（`utils/metrics.py`）。
- `Cohen’s Kappa`：一致性系数（`utils/metrics.py`）。

评估脚本还会输出混淆矩阵与各类 Precision/Recall/F1/IoU 统计（`scripts/evaluation/evaluate_model.py`）。

## 项目结构

```
├── datasets/                # 数据加载与封装（如 SarCropDataset）
├── models/                  # 模型定义（含 UNet-ConvLSTM 等）
├── scripts/
│   ├── data_processing/     # 数据处理：标签、裁片、重映射
│   ├── training/            # 训练脚本
│   └── evaluation/          # 评估与可视化脚本
├── utils/                   # 指标与通用可视化工具
├── data/                    # 原始/中间数据（本地放置，不纳入版本控制）
├── dataset_crop/            # 生成的训练/验证/测试补丁数据
├── checkpoints/             # 训练权重与日志
└── evaluation_results/      # 评估输出
```

## 注意事项

- 若数据路径与脚本默认不同，请编辑对应脚本顶部的路径配置或评估脚本中的 `config`。
- 训练默认配置：批次大小 8、学习率 1e-3、训练轮数 ~50（可在训练脚本中调整）。
- 训练与评估建议使用 GPU；请根据显存调节 `batch_size`。
- 可视化脚本使用中文字体（SimHei/DejaVu Sans），若出现字体缺失可改为英文字体以避免乱码。

---

如需进一步定制（模型结构、损失函数、采样策略等），可参照对应目录下的脚本与注释进行修改。欢迎提出问题与建议！