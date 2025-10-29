# Crop-Classification-Based-on-Time-Series-SAR

基于时间序列SAR数据的农作物分类深度学习项目，使用U-Net和DeepLabV3+模型进行语义分割，支持24通道输入和9类农作物分类。

## 项目结构

```
project/
├── datasets/                # 数据集模块
├── models/                  # 模型模块  
├── scripts/                 # 脚本目录
│   ├── training/           # 训练脚本
│   ├── evaluation/         # 评估脚本
│   ├── data_processing/    # 数据处理脚本
│   └── utils/              # 工具脚本
├── dataset_crop/           # 数据集
├── checkpoints/            # 模型检查点
└── logs/                   # 训练日志
```

## 数据格式

- **输入**: `[batch, 24, 128, 128]` - SAR VV/VH 12时相影像
- **标签**: `[batch, 128, 128]` - 9类农作物分类 (0-8)
- **类别**: 背景、柑橘、落叶果树、大田作物、谷物、牧草、蔬菜、葡萄园、幼龄多年生

## 快速开始

### 1. 环境要求
```bash
pip install torch torchvision numpy matplotlib scikit-learn
```

### 2. 训练模型
```bash
# 单模型训练
python scripts/training/train_unet.py

# 多模型训练
python scripts/training/train_multi_models.py unet --num_epochs 50 --batch_size 8
```

### 3. 评估模型
```bash
python scripts/evaluation/evaluate_model.py
```

### 4. 测试数据加载
```bash
python scripts/utils/test_dataloader.py
```

## 训练配置

- **批次大小**: 8
- **学习率**: 1e-3  
- **训练轮数**: 50
- **损失函数**: CrossEntropy + Dice Loss
- **优化器**: Adam

## 输出文件

- `checkpoints/`: 模型检查点和训练历史
  - `best_model.pth`: 最佳模型权重
  - `training_history.png`: 训练曲线图
  - `training_history.txt`: 训练历史数据
  - `predictions_epoch_*.png`: 预测结果可视化
- `evaluation_results/`: 评估结果和可视化

## 主要功能

- 支持UNet和DeepLabV3+模型
- 多种损失函数选择
- 自动保存最佳模型
- 本地matplotlib可视化训练过程
- 详细的评估指标和预测结果可视化

## 使用说明

详细的项目结构和使用方法请参考 `PROJECT_STRUCTURE.md` 文件。