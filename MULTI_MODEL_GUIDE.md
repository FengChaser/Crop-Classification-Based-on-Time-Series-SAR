# 多模型SAR作物分类训练系统

## 概述

本系统现在支持两种经典的分割网络：
- **UNet**: 经典的U型网络，参数量约31M
- **DeepLabV3+**: 基于Atrous卷积的分割网络，参数量约16.7M

## 模型对比

| 模型 | 参数量 | 模型大小 | 推理时间 | 特点 |
|------|--------|----------|----------|------|
| UNet | 31.05M | 118.4 MB | ~8.1ms | 经典U型结构，跳跃连接 |
| DeepLabV3+ | 16.67M | 63.6 MB | ~6.5ms | Atrous卷积，多尺度特征 |

## 快速开始

### 1. 测试系统
```bash
# 运行完整测试
python test_multi_models.py
```

### 2. 训练UNet模型
```bash
# 使用组合损失训练UNet
python train_multi_models.py --model unet --loss combined

# 使用Focal损失训练UNet
python train_multi_models.py --model unet --loss focal --num_epochs 50
```

### 3. 训练DeepLabV3+模型
```bash
# 使用组合损失训练DeepLabV3+
python train_multi_models.py --model deeplabv3plus --loss combined

# 使用Dice损失训练DeepLabV3+
python train_multi_models.py --model deeplabv3plus --loss dice --num_epochs 50
```

## 训练参数

### 模型选择
- `--model unet`: 使用UNet网络
- `--model deeplabv3plus`: 使用DeepLabV3+网络

### 损失函数选择
- `--loss crossentropy`: 标准交叉熵损失
- `--loss focal`: Focal损失（处理类别不平衡）
- `--loss dice`: Dice损失（分割任务专用）
- `--loss combined`: 组合损失（CrossEntropy + Dice）

### 其他参数
```bash
--data_root ./dataset_crop          # 数据集路径
--batch_size 8                      # 批次大小
--num_workers 4                     # 数据加载线程数
--learning_rate 0.001               # 学习率
--num_epochs 100                    # 训练轮数
--save_dir ./checkpoints            # 模型保存目录
--experiment_name my_experiment     # 实验名称
```

## 完整训练示例

```bash
# 训练DeepLabV3+模型，使用组合损失，训练100轮
python train_multi_models.py \
    --model deeplabv3plus \
    --loss combined \
    --num_epochs 100 \
    --batch_size 8 \
    --learning_rate 0.001 \
    --experiment_name deeplabv3plus_combined_100epochs

# 训练UNet模型，使用Focal损失，训练50轮
python train_multi_models.py \
    --model unet \
    --loss focal \
    --num_epochs 50 \
    --batch_size 4 \
    --learning_rate 0.0005 \
    --experiment_name unet_focal_50epochs
```

## 数据格式

### 输入数据 (x)
- **形状**: `[batch, 24, 128, 128]`
- **类型**: `float32`
- **内容**: SAR VV/VH图像堆栈
  - 前12通道: VV极化数据（12个时相）
  - 后12通道: VH极化数据（12个时相）

### 标签数据 (y)
- **形状**: `[batch, 128, 128]`
- **类型**: `long`
- **值域**: 0-7（8个类别）
  - 0: 背景
  - 1-7: 不同作物类型

## 输出结果

训练完成后，在指定的保存目录中会生成：

```
checkpoints/
└── experiment_name/
    ├── config.json              # 训练配置
    ├── best_model.pth          # 最佳模型权重
    ├── final_model.pth         # 最终模型权重
    ├── training_log.txt        # 训练日志
    └── predictions/            # 预测结果可视化
        ├── epoch_10_predictions.png
        ├── epoch_20_predictions.png
        └── ...
```

## 模型评估

训练完成后，可以使用评估脚本：

```bash
# 评估训练好的模型
python evaluate_model.py --model_path ./checkpoints/experiment_name/best_model.pth
```

## 性能建议

### UNet
- **优势**: 结构简单，训练稳定，适合小数据集
- **适用场景**: 数据量较少，需要精细分割边界
- **推荐损失**: combined（组合损失）

### DeepLabV3+
- **优势**: 参数少，推理快，多尺度特征提取
- **适用场景**: 大数据集，需要实时推理
- **推荐损失**: focal（处理类别不平衡）

## 注意事项

1. **GPU内存**: 建议至少8GB显存
2. **批次大小**: 根据显存调整，UNet建议4-8，DeepLabV3+建议8-16
3. **学习率**: 建议从0.001开始，根据收敛情况调整
4. **数据增强**: 可在数据集类中添加自定义变换
5. **可视化**: 训练过程会自动生成matplotlib图表和历史数据文件

## 故障排除

### CUDA内存不足
```bash
# 减小批次大小
--batch_size 4

# 减少工作线程
--num_workers 2
```

### 训练不收敛
```bash
# 降低学习率
--learning_rate 0.0005

# 尝试不同损失函数
--loss focal  # 或 --loss combined
```

### 标签值错误
系统会自动重映射标签值到0-7范围，无需手动处理。