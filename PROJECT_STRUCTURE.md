# SAR作物分类项目结构

## 项目概述
这是一个基于SAR（合成孔径雷达）数据的作物分类深度学习项目，使用UNet和DeepLabV3+模型进行语义分割。

## 目录结构

```
d:\Feng\SAR\project\
├── README.md                    # 项目说明文档
├── MULTI_MODEL_GUIDE.md        # 多模型使用指南
├── PROJECT_STRUCTURE.md        # 项目结构说明（本文件）
├── 
├── datasets\                    # 数据集模块
│   ├── __init__.py
│   └── sar_crop_dataset.py     # SAR作物数据集类
├── 
├── models\                      # 模型定义
│   ├── __init__.py
│   ├── unet.py                 # UNet模型实现
│   └── deeplabv3plus.py        # DeepLabV3+模型实现
├── 
├── scripts\                     # 脚本目录
│   ├── training\               # 训练脚本
│   │   ├── train_multi_models.py  # 多模型训练脚本（主要）
│   │   └── train_unet.py          # UNet专用训练脚本
│   ├── evaluation\             # 评估脚本
│   │   └── evaluate_model.py      # 模型评估脚本
│   ├── data_processing\        # 数据处理脚本
│   │   ├── make_crop_only_label.py    # 创建仅作物标签
│   │   ├── make_patches_crop_only.py  # 创建数据切片
│   │   └── remap_labels.py            # 标签重映射（已完成）
│   └── utils\                  # 工具脚本
│       └── test_dataloader.py     # 数据加载器测试
├── 
├── dataset_crop\               # 数据集目录
│   ├── index.csv              # 数据索引文件
│   ├── labels\                # 标签文件（重映射后，0-8连续值）
│   ├── vh\                    # VH极化数据
│   └── vv\                    # VV极化数据
├── 
├── data\                      # 原始数据
│   ├── sub_ground_truth.tif
│   ├── sub_ground_truth_croponly.tif
│   ├── sub_ground_truth_croponly_colored.png
│   ├── subset_S1A_VH_Stack_Spk_Box.tif
│   └── subset_S1A_VV_Stack_Spk_Box.tif
├── 
├── checkpoints\               # 模型检查点
│   ├── test_deeplabv3plus\
│   ├── unet_combined_1761723340\
│   └── unet_combined_1761723410\
└── 
└── logs\                      # 训练日志
    ├── test_deeplabv3plus\
    ├── unet_combined_1761723340\
    └── unet_combined_1761723410\
```

## 使用说明

### 训练模型
```bash
# 使用多模型训练脚本（推荐）
python scripts/training/train_multi_models.py --model unet --num_epochs 50 --batch_size 8

# 支持的模型: unet, deeplabv3plus
# 支持的损失函数: crossentropy, focal, dice, combined
```

### 评估模型
```bash
python scripts/evaluation/evaluate_model.py
```

### 测试数据加载器
```bash
python scripts/utils/test_dataloader.py
```

## 数据集信息
- **输入**: 24通道SAR数据（VH + VV极化，各12个时间序列）
- **输出**: 9类作物分割标签（0-8连续值）
- **图像尺寸**: 128x128像素
- **数据格式**: NumPy数组(.npy文件)

## 模型信息
1. **UNet**: 经典的U型网络，适合医学图像分割
2. **DeepLabV3+**: 基于空洞卷积的语义分割网络

## 注意事项
1. 标签已经重映射为连续值（0-8），无需再次处理
2. 所有脚本都已更新路径引用，可以直接使用
3. 训练时建议使用GPU加速
4. 训练过程会自动生成本地可视化图表和历史数据文件

## 更新历史
- 2024-10-29: 完成项目结构整理，删除临时文件，重新组织目录结构
- 2024-10-29: 完成标签重映射，统一使用连续标签值（0-8）
- 2024-10-29: 移除TensorBoard依赖，改用本地matplotlib可视化