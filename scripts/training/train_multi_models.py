# -*- coding: utf-8 -*-
"""
多模型训练脚本 - SAR农作物分类
支持UNet和DeepLabV3+等多种分割网络
"""

import os
import sys
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 本地训练记录
training_history = {
    'train_loss': [],
    'val_loss': [],
    'val_accuracy': [],
    'val_miou': [],
    'val_mdice': [],
    'learning_rate': []
}

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from datasets.sar_crop_dataset import SarCropDataset
from models.unet import UNet
from models.deeplabv3plus import DeepLabV3Plus


class FocalLoss(nn.Module):
    """Focal Loss用于处理类别不平衡问题"""
    
    def __init__(self, alpha=1, gamma=2, num_classes=9, ignore_index=-100):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        
    def forward(self, inputs, targets):
        # 确保标签在有效范围内
        targets = torch.clamp(targets, 0, self.num_classes - 1)
        
        ce_loss = nn.CrossEntropyLoss(ignore_index=self.ignore_index)(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss


class DiceLoss(nn.Module):
    """Dice损失函数"""
    def __init__(self, num_classes=9, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.num_classes = num_classes
        self.smooth = smooth
    
    def forward(self, inputs, targets):
        # 应用softmax
        inputs = torch.softmax(inputs, dim=1)
        
        # 确保标签在有效范围内
        targets = torch.clamp(targets, 0, self.num_classes - 1)
        
        # 转换为one-hot编码
        targets_one_hot = torch.zeros_like(inputs)
        targets_one_hot.scatter_(1, targets.unsqueeze(1), 1)
        
        # 计算Dice系数
        intersection = (inputs * targets_one_hot).sum(dim=(2, 3))
        union = inputs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))
        
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


class CombinedLoss(nn.Module):
    """组合损失：CrossEntropy + Dice"""
    
    def __init__(self, ce_weight=0.7, dice_weight=0.3, num_classes=9):
        super(CombinedLoss, self).__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_loss = DiceLoss(num_classes=num_classes)
        
    def forward(self, inputs, targets):
        ce = self.ce_loss(inputs, targets)
        dice = self.dice_loss(inputs, targets)
        return self.ce_weight * ce + self.dice_weight * dice


def get_model(model_name, n_channels=24, n_classes=9):
    """根据名称创建模型"""
    if model_name.lower() == 'unet':
        return UNet(n_channels=n_channels, n_classes=n_classes)
    elif model_name.lower() == 'deeplabv3plus':
        return DeepLabV3Plus(n_channels=n_channels, n_classes=n_classes)
    else:
        raise ValueError(f"不支持的模型: {model_name}. 支持的模型: ['unet', 'deeplabv3plus']")


def get_loss_function(loss_name, num_classes=9):
    """根据名称创建损失函数"""
    if loss_name.lower() == 'crossentropy':
        return nn.CrossEntropyLoss()
    elif loss_name.lower() == 'focal':
        return FocalLoss(num_classes=num_classes)
    elif loss_name.lower() == 'dice':
        return DiceLoss(num_classes=num_classes)
    elif loss_name.lower() == 'combined':
        return CombinedLoss(num_classes=num_classes)
    else:
        raise ValueError(f"不支持的损失函数: {loss_name}. 支持的损失函数: ['crossentropy', 'focal', 'dice', 'combined']")


def calculate_metrics(pred, target, num_classes=9):
    """计算分割指标"""
    pred = pred.cpu().numpy()
    target = target.cpu().numpy()
    
    metrics = {}
    
    # 整体准确率
    accuracy = (pred == target).mean()
    metrics['accuracy'] = accuracy
    
    # 每类IoU和Dice
    ious = []
    dices = []
    
    for c in range(num_classes):
        pred_c = (pred == c)
        target_c = (target == c)
        
        intersection = (pred_c & target_c).sum()
        union = (pred_c | target_c).sum()
        
        if union > 0:
            iou = intersection / union
            dice = 2 * intersection / (pred_c.sum() + target_c.sum())
        else:
            iou = 1.0 if intersection == 0 else 0.0
            dice = 1.0 if intersection == 0 else 0.0
            
        ious.append(iou)
        dices.append(dice)
    
    metrics['mean_iou'] = np.mean(ious)
    metrics['mean_dice'] = np.mean(dices)
    metrics['class_ious'] = ious
    metrics['class_dices'] = dices
    
    return metrics


def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    total_samples = 0
    
    for batch_idx, (data, target) in enumerate(dataloader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * data.size(0)
        total_samples += data.size(0)
        
        if batch_idx % 10 == 0:
            print(f'Epoch {epoch}, Batch {batch_idx}/{len(dataloader)}, '
                  f'Loss: {loss.item():.6f}')
    
    avg_loss = total_loss / total_samples
    return avg_loss


def validate_epoch(model, dataloader, criterion, device):
    """验证一个epoch"""
    model.eval()
    total_loss = 0
    total_samples = 0
    all_metrics = []
    
    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            
            output = model(data)
            loss = criterion(output, target)
            
            total_loss += loss.item() * data.size(0)
            total_samples += data.size(0)
            
            # 计算指标
            pred = torch.argmax(output, dim=1)
            metrics = calculate_metrics(pred, target)
            all_metrics.append(metrics)
    
    avg_loss = total_loss / total_samples
    
    # 平均指标
    avg_metrics = {}
    for key in all_metrics[0].keys():
        if key in ['accuracy', 'mean_iou', 'mean_dice']:
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])
    
    return avg_loss, avg_metrics


def save_checkpoint(model, optimizer, epoch, loss, metrics, filepath):
    """保存模型检查点"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'metrics': metrics,
    }, filepath)


def visualize_prediction(model, dataloader, device, save_path, num_samples=4):
    """可视化预测结果"""
    model.eval()
    
    # 类别颜色映射
    colors = [
        [1.0, 1.0, 1.0],      # 0 背景 白色
        [1.0, 0.6, 0.0],      # 1 柑橘 橙色
        [1.0, 1.0, 0.2],      # 2 落叶果树 黄色
        [0.6, 1.0, 0.6],      # 3 大田作物 浅绿色
        [0.0, 0.5, 0.0],      # 4 谷物 深绿色
        [0.0, 1.0, 1.0],      # 5 牧草 青色
        [1.0, 0.6, 0.8],      # 6 蔬菜 粉色
        [0.7, 0.4, 1.0],      # 7 葡萄园 紫色
        [0.6, 0.4, 0.2],      # 8 幼龄多年生 棕色
    ]
    
    with torch.no_grad():
        data, target = next(iter(dataloader))
        data, target = data.to(device), target.to(device)
        
        output = model(data)
        pred = torch.argmax(output, dim=1)
        
        # 选择前几个样本进行可视化
        fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4*num_samples))
        
        for i in range(min(num_samples, data.size(0))):
            # 输入图像 (显示第一个VV通道)
            axes[i, 0].imshow(data[i, 0].cpu().numpy(), cmap='gray')
            axes[i, 0].set_title(f'Input (VV Ch.1)')
            axes[i, 0].axis('off')
            
            # 真实标签
            target_colored = np.zeros((128, 128, 3))
            for c in range(9):
                mask = target[i].cpu().numpy() == c
                target_colored[mask] = colors[c]
            axes[i, 1].imshow(target_colored)
            axes[i, 1].set_title('Ground Truth')
            axes[i, 1].axis('off')
            
            # 预测结果
            pred_colored = np.zeros((128, 128, 3))
            for c in range(9):
                mask = pred[i].cpu().numpy() == c
                pred_colored[mask] = colors[c]
            axes[i, 2].imshow(pred_colored)
            axes[i, 2].set_title('Prediction')
            axes[i, 2].axis('off')
        
        plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_training_history(history, save_dir):
    """绘制训练历史曲线"""
    epochs = range(1, len(history['train_loss']) + 1)
    
    # 创建2x2的子图
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training History', fontsize=16)
    
    # 损失曲线
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0, 0].set_title('Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 准确率曲线
    axes[0, 1].plot(epochs, history['val_accuracy'], 'g-', label='Val Accuracy', linewidth=2)
    axes[0, 1].set_title('Validation Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # mIoU曲线
    axes[1, 0].plot(epochs, history['val_miou'], 'm-', label='Val mIoU', linewidth=2)
    axes[1, 0].set_title('Validation mIoU')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('mIoU')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # mDice曲线
    axes[1, 1].plot(epochs, history['val_mdice'], 'c-', label='Val mDice', linewidth=2)
    axes[1, 1].set_title('Validation mDice')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('mDice')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片
    save_path = os.path.join(save_dir, 'training_history.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'训练历史曲线已保存到: {save_path}')
    
    # 保存训练历史数据
    history_file = os.path.join(save_dir, 'training_history.txt')
    with open(history_file, 'w') as f:
        f.write("Epoch\tTrain_Loss\tVal_Loss\tVal_Accuracy\tVal_mIoU\tVal_mDice\tLearning_Rate\n")
        for i in range(len(history['train_loss'])):
            f.write(f"{i+1}\t{history['train_loss'][i]:.6f}\t{history['val_loss'][i]:.6f}\t"
                   f"{history['val_accuracy'][i]:.4f}\t{history['val_miou'][i]:.4f}\t"
                   f"{history['val_mdice'][i]:.4f}\t{history['learning_rate'][i]:.8f}\n")
    print(f'训练历史数据已保存到: {history_file}')


def main():
    parser = argparse.ArgumentParser(description='SAR农作物分类训练脚本')
    
    # 模型参数
    parser.add_argument('--model', type=str, default='unet', 
                       choices=['unet', 'deeplabv3plus'],
                       help='选择模型架构')
    parser.add_argument('--loss', type=str, default='combined',
                       choices=['crossentropy', 'focal', 'dice', 'combined'],
                       help='选择损失函数')
    
    # 训练参数
    parser.add_argument('--data_root', type=str, default='./dataset_crop',
                       help='数据集根目录')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='批次大小')
    parser.add_argument('--num_workers', type=int, default=2,
                       help='数据加载器工作进程数')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                       help='学习率')
    parser.add_argument('--num_epochs', type=int, default=50,
                       help='训练轮数')
    
    # 输出参数
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                       help='模型保存目录')
    parser.add_argument('--log_dir', type=str, default='./logs',
                       help='日志保存目录')
    parser.add_argument('--experiment_name', type=str, default='',
                       help='实验名称（用于区分不同实验）')
    
    args = parser.parse_args()
    
    # 设置实验名称
    if not args.experiment_name:
        args.experiment_name = f"{args.model}_{args.loss}_{int(time.time())}"
    
    # 创建实验目录
    save_dir = os.path.join(args.save_dir, args.experiment_name)
    log_dir = os.path.join(args.log_dir, args.experiment_name)
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    print(f"实验名称: {args.experiment_name}")
    print(f"模型: {args.model}")
    print(f"损失函数: {args.loss}")
    
    # 创建数据集和数据加载器
    train_dataset = SarCropDataset(args.data_root, split='train')
    val_dataset = SarCropDataset(args.data_root, split='val')
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    
    # 创建模型
    model = get_model(args.model, n_channels=24, n_classes=9).to(device)
    print(f"模型信息: {model.get_model_info()}")
    
    # 损失函数和优化器
    criterion = get_loss_function(args.loss, num_classes=9)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
    
    # 初始化训练历史记录
    global training_history
    training_history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_miou': [],
        'val_mdice': [],
        'learning_rate': []
    }
    
    # 保存配置
    config_file = os.path.join(save_dir, 'config.txt')
    with open(config_file, 'w') as f:
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")
        f.write(f"device: {device}\n")
        f.write(f"model_info: {model.get_model_info()}\n")
    
    # 训练循环
    best_val_loss = float('inf')
    
    for epoch in range(args.num_epochs):
        start_time = time.time()
        
        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        
        # 验证
        val_loss, val_metrics = validate_epoch(model, val_loader, criterion, device)
        
        # 学习率调度
        scheduler.step(val_loss)
        
        epoch_time = time.time() - start_time
        
        # 打印结果
        print(f'Epoch {epoch+1}/{args.num_epochs}:')
        print(f'  Train Loss: {train_loss:.6f}')
        print(f'  Val Loss: {val_loss:.6f}')
        print(f'  Val Accuracy: {val_metrics["accuracy"]:.4f}')
        print(f'  Val mIoU: {val_metrics["mean_iou"]:.4f}')
        print(f'  Val mDice: {val_metrics["mean_dice"]:.4f}')
        print(f'  Time: {epoch_time:.2f}s')
        print('-' * 50)
        
        # 记录训练历史
        training_history['train_loss'].append(train_loss)
        training_history['val_loss'].append(val_loss)
        training_history['val_accuracy'].append(val_metrics['accuracy'])
        training_history['val_miou'].append(val_metrics['mean_iou'])
        training_history['val_mdice'].append(val_metrics['mean_dice'])
        training_history['learning_rate'].append(optimizer.param_groups[0]['lr'])
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model, optimizer, epoch, val_loss, val_metrics,
                os.path.join(save_dir, 'best_model.pth')
            )
            print(f'保存最佳模型 (Val Loss: {val_loss:.6f})')
        
        # 定期保存检查点
        if (epoch + 1) % 10 == 0:
            save_checkpoint(
                model, optimizer, epoch, val_loss, val_metrics,
                os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pth')
            )
            
            # 可视化预测结果
            visualize_prediction(
                model, val_loader, device,
                os.path.join(save_dir, f'predictions_epoch_{epoch+1}.png')
            )
    
    # 绘制训练历史曲线
    plot_training_history(training_history, save_dir)
    
    print('训练完成！')
    print(f'结果保存在: {save_dir}')


if __name__ == '__main__':
    main()