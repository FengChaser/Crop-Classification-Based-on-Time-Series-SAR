# -*- coding: utf-8 -*-
"""
模型评估脚本 - SAR农作物分类
用于测试集评估、混淆矩阵分析和详细可视化
"""

import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from pathlib import Path

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from datasets.sar_crop_dataset import SarCropDataset
from models.unet import UNet


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.class_names = [
            '背景', '柑橘', '落叶果树', '大田作物', 
            '谷物', '牧草', '蔬菜', '葡萄园', '幼龄多年生'
        ]
        
    def evaluate_dataset(self, dataloader):
        """评估整个数据集"""
        self.model.eval()
        
        all_preds = []
        all_targets = []
        total_loss = 0
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for data, target in dataloader:
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                loss = criterion(output, target)
                total_loss += loss.item()
                
                pred = torch.argmax(output, dim=1)
                
                all_preds.append(pred.cpu().numpy())
                all_targets.append(target.cpu().numpy())
        
        # 合并所有预测和目标
        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        
        avg_loss = total_loss / len(dataloader)
        
        return all_preds, all_targets, avg_loss
    
    def calculate_detailed_metrics(self, preds, targets):
        """计算详细指标"""
        # 展平为1D数组
        preds_flat = preds.flatten()
        targets_flat = targets.flatten()
        
        # 整体准确率
        accuracy = (preds_flat == targets_flat).mean()
        
        # 每类指标
        metrics = {}
        for c in range(len(self.class_names)):
            pred_c = (preds_flat == c)
            target_c = (targets_flat == c)
            
            # True Positive, False Positive, False Negative
            tp = (pred_c & target_c).sum()
            fp = (pred_c & ~target_c).sum()
            fn = (~pred_c & target_c).sum()
            
            # Precision, Recall, F1
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            # IoU
            intersection = tp
            union = tp + fp + fn
            iou = intersection / union if union > 0 else 0
            
            metrics[self.class_names[c]] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'iou': iou,
                'support': target_c.sum()
            }
        
        # 计算平均指标
        avg_metrics = {
            'accuracy': accuracy,
            'macro_precision': np.mean([m['precision'] for m in metrics.values()]),
            'macro_recall': np.mean([m['recall'] for m in metrics.values()]),
            'macro_f1': np.mean([m['f1'] for m in metrics.values()]),
            'macro_iou': np.mean([m['iou'] for m in metrics.values()]),
        }
        
        return metrics, avg_metrics
    
    def plot_confusion_matrix(self, preds, targets, save_path):
        """绘制混淆矩阵"""
        preds_flat = preds.flatten()
        targets_flat = targets.flatten()
        
        cm = confusion_matrix(targets_flat, preds_flat, labels=range(len(self.class_names)))
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names,
                    yticklabels=self.class_names)
        plt.title('混淆矩阵')
        plt.xlabel('预测类别')
        plt.ylabel('真实类别')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_class_metrics(self, metrics, save_path):
        """绘制各类别指标"""
        classes = list(metrics.keys())
        precision = [metrics[c]['precision'] for c in classes]
        recall = [metrics[c]['recall'] for c in classes]
        f1 = [metrics[c]['f1'] for c in classes]
        iou = [metrics[c]['iou'] for c in classes]
        
        x = np.arange(len(classes))
        width = 0.2
        
        fig, ax = plt.subplots(figsize=(15, 8))
        
        ax.bar(x - 1.5*width, precision, width, label='Precision', alpha=0.8)
        ax.bar(x - 0.5*width, recall, width, label='Recall', alpha=0.8)
        ax.bar(x + 0.5*width, f1, width, label='F1-Score', alpha=0.8)
        ax.bar(x + 1.5*width, iou, width, label='IoU', alpha=0.8)
        
        ax.set_xlabel('类别')
        ax.set_ylabel('指标值')
        ax.set_title('各类别性能指标')
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def visualize_samples(self, dataloader, save_path, num_samples=8):
        """可视化样本预测结果"""
        self.model.eval()
        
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
            data, target = data.to(self.device), target.to(self.device)
            
            output = self.model(data)
            pred = torch.argmax(output, dim=1)
            
            # 计算每个样本的准确率
            sample_accuracies = []
            for i in range(data.size(0)):
                acc = (pred[i] == target[i]).float().mean().item()
                sample_accuracies.append(acc)
            
            fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4*num_samples))
            
            for i in range(min(num_samples, data.size(0))):
                # VV通道第1时相
                axes[i, 0].imshow(data[i, 0].cpu().numpy(), cmap='gray')
                axes[i, 0].set_title(f'VV Ch.1')
                axes[i, 0].axis('off')
                
                # VH通道第1时相
                axes[i, 1].imshow(data[i, 12].cpu().numpy(), cmap='gray')
                axes[i, 1].set_title(f'VH Ch.1')
                axes[i, 1].axis('off')
                
                # 真实标签
                target_colored = np.zeros((128, 128, 3))
                for c in range(9):
                    mask = target[i].cpu().numpy() == c
                    target_colored[mask] = colors[c]
                axes[i, 2].imshow(target_colored)
                axes[i, 2].set_title('Ground Truth')
                axes[i, 2].axis('off')
                
                # 预测结果
                pred_colored = np.zeros((128, 128, 3))
                for c in range(9):
                    mask = pred[i].cpu().numpy() == c
                    pred_colored[mask] = colors[c]
                axes[i, 3].imshow(pred_colored)
                axes[i, 3].set_title(f'Prediction (Acc: {sample_accuracies[i]:.3f})')
                axes[i, 3].axis('off')
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()


def load_model(checkpoint_path, device):
    """加载训练好的模型"""
    model = UNet(n_channels=24, n_classes=9).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"加载模型检查点: epoch {checkpoint['epoch']}")
    print(f"验证损失: {checkpoint['loss']:.6f}")
    
    return model


def main():
    # 配置参数
    config = {
        'data_root': './dataset_crop',
        'checkpoint_path': './checkpoints/best_model.pth',
        'results_dir': './evaluation_results',
        'batch_size': 8,
        'num_workers': 2,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    print(f"使用设备: {config['device']}")
    
    # 创建结果目录
    Path(config['results_dir']).mkdir(exist_ok=True)
    
    # 检查模型文件是否存在
    if not os.path.exists(config['checkpoint_path']):
        print(f"错误: 找不到模型文件 {config['checkpoint_path']}")
        print("请先运行训练脚本 train_unet.py")
        return
    
    # 加载模型
    model = load_model(config['checkpoint_path'], config['device'])
    
    # 创建测试数据集
    test_dataset = SarCropDataset(config['data_root'], split='test')
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config['batch_size'], 
        shuffle=False, 
        num_workers=config['num_workers']
    )
    
    print(f"测试集大小: {len(test_dataset)}")
    
    # 创建评估器
    evaluator = ModelEvaluator(model, config['device'])
    
    # 评估模型
    print("开始评估...")
    preds, targets, avg_loss = evaluator.evaluate_dataset(test_loader)
    
    print(f"测试损失: {avg_loss:.6f}")
    
    # 计算详细指标
    class_metrics, avg_metrics = evaluator.calculate_detailed_metrics(preds, targets)
    
    # 打印结果
    print("\n=== 整体指标 ===")
    print(f"准确率: {avg_metrics['accuracy']:.4f}")
    print(f"平均精确率: {avg_metrics['macro_precision']:.4f}")
    print(f"平均召回率: {avg_metrics['macro_recall']:.4f}")
    print(f"平均F1分数: {avg_metrics['macro_f1']:.4f}")
    print(f"平均IoU: {avg_metrics['macro_iou']:.4f}")
    
    print("\n=== 各类别指标 ===")
    for class_name, metrics in class_metrics.items():
        print(f"{class_name:8s}: Precision={metrics['precision']:.3f}, "
              f"Recall={metrics['recall']:.3f}, F1={metrics['f1']:.3f}, "
              f"IoU={metrics['iou']:.3f}, Support={metrics['support']}")
    
    # 保存结果
    results_file = os.path.join(config['results_dir'], 'evaluation_results.txt')
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write("=== SAR农作物分类模型评估结果 ===\n\n")
        f.write(f"测试损失: {avg_loss:.6f}\n\n")
        
        f.write("=== 整体指标 ===\n")
        f.write(f"准确率: {avg_metrics['accuracy']:.4f}\n")
        f.write(f"平均精确率: {avg_metrics['macro_precision']:.4f}\n")
        f.write(f"平均召回率: {avg_metrics['macro_recall']:.4f}\n")
        f.write(f"平均F1分数: {avg_metrics['macro_f1']:.4f}\n")
        f.write(f"平均IoU: {avg_metrics['macro_iou']:.4f}\n\n")
        
        f.write("=== 各类别指标 ===\n")
        for class_name, metrics in class_metrics.items():
            f.write(f"{class_name:8s}: Precision={metrics['precision']:.3f}, "
                   f"Recall={metrics['recall']:.3f}, F1={metrics['f1']:.3f}, "
                   f"IoU={metrics['iou']:.3f}, Support={metrics['support']}\n")
    
    # 生成可视化图表
    print("\n生成可视化图表...")
    
    # 混淆矩阵
    evaluator.plot_confusion_matrix(
        preds, targets, 
        os.path.join(config['results_dir'], 'confusion_matrix.png')
    )
    
    # 类别指标图
    evaluator.plot_class_metrics(
        class_metrics,
        os.path.join(config['results_dir'], 'class_metrics.png')
    )
    
    # 样本可视化
    evaluator.visualize_samples(
        test_loader,
        os.path.join(config['results_dir'], 'sample_predictions.png')
    )
    
    print(f"\n评估完成！结果保存在: {config['results_dir']}")


if __name__ == '__main__':
    main()