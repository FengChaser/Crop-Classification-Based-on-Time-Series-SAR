#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可视化 sub_ground_truth.tif 标签文件
显示数字标签（0,1,2,3...）而不是具体类别名称
"""

import numpy as np
import matplotlib.pyplot as plt
import rasterio
from pathlib import Path
import matplotlib.colors as mcolors

def visualize_ground_truth(tif_path, save_path=None):
    """
    可视化地面真值标签文件
    
    Args:
        tif_path: .tif文件路径
        save_path: 保存图片的路径，如果为None则显示图片
    """
    try:
        # 读取TIFF文件
        with rasterio.open(tif_path) as src:
            label_data = src.read(1)  # 读取第一个波段
            
        print(f"📊 标签数据信息:")
        print(f"   - 数据形状: {label_data.shape}")
        print(f"   - 数据类型: {label_data.dtype}")
        print(f"   - 数值范围: {label_data.min()} ~ {label_data.max()}")
        
        # 获取唯一标签值
        unique_labels = np.unique(label_data)
        print(f"   - 唯一标签: {unique_labels}")
        print(f"   - 标签数量: {len(unique_labels)}")
        
        # 创建颜色映射
        n_classes = len(unique_labels)
        
        # 使用tab20颜色映射，如果类别太多则使用viridis
        if n_classes <= 20:
            cmap = plt.cm.tab20
        else:
            cmap = plt.cm.viridis
            
        # 创建离散颜色映射
        colors = [cmap(i / max(n_classes-1, 1)) for i in range(n_classes)]
        discrete_cmap = mcolors.ListedColormap(colors)
        
        # 创建标签到颜色索引的映射
        label_to_index = {label: i for i, label in enumerate(unique_labels)}
        
        # 将标签数据映射到颜色索引
        indexed_data = np.zeros_like(label_data)
        for label, index in label_to_index.items():
            indexed_data[label_data == label] = index
        
        # 创建可视化
        plt.figure(figsize=(12, 10))
        
        # 显示图像
        im = plt.imshow(indexed_data, cmap=discrete_cmap, vmin=0, vmax=n_classes-1)
        
        # 添加颜色条
        cbar = plt.colorbar(im, shrink=0.8, aspect=20)
        cbar.set_label('标签类别', fontsize=12)
        
        # 设置颜色条刻度为实际标签值
        cbar.set_ticks(range(n_classes))
        cbar.set_ticklabels([str(label) for label in unique_labels])
        
        plt.title('Ground Truth 标签可视化', fontsize=14, fontweight='bold')
        plt.xlabel('X 坐标 (像素)', fontsize=12)
        plt.ylabel('Y 坐标 (像素)', fontsize=12)
        
        # 添加网格
        plt.grid(True, alpha=0.3)
        
        # 调整布局
        plt.tight_layout()
        
        # 保存或显示
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ 可视化已保存到: {save_path}")
        else:
            plt.show()
            
        return label_data, unique_labels
        
    except FileNotFoundError:
        print(f"❌ 文件不存在: {tif_path}")
        print("📝 生成示例数据进行演示...")
        
        # 生成示例数据
        np.random.seed(42)
        height, width = 500, 500
        
        # 创建具有不同区域的示例标签数据
        label_data = np.zeros((height, width), dtype=np.uint8)
        
        # 添加不同的标签区域
        label_data[100:200, 100:200] = 1  # 区域1
        label_data[250:350, 150:250] = 2  # 区域2
        label_data[50:150, 300:400] = 3   # 区域3
        label_data[300:400, 50:150] = 4   # 区域4
        label_data[350:450, 300:450] = 5  # 区域5
        
        # 添加一些随机噪声
        noise_mask = np.random.random((height, width)) < 0.05
        label_data[noise_mask] = np.random.choice([6, 7, 8], size=np.sum(noise_mask))
        
        unique_labels = np.unique(label_data)
        print(f"📊 示例数据信息:")
        print(f"   - 数据形状: {label_data.shape}")
        print(f"   - 唯一标签: {unique_labels}")
        
        # 可视化示例数据
        n_classes = len(unique_labels)
        cmap = plt.cm.tab10 if n_classes <= 10 else plt.cm.viridis
        
        plt.figure(figsize=(12, 10))
        im = plt.imshow(label_data, cmap=cmap)
        
        cbar = plt.colorbar(im, shrink=0.8, aspect=20)
        cbar.set_label('标签类别', fontsize=12)
        
        plt.title('Ground Truth 标签可视化 (示例数据)', fontsize=14, fontweight='bold')
        plt.xlabel('X 坐标 (像素)', fontsize=12)
        plt.ylabel('Y 坐标 (像素)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ 示例可视化已保存到: {save_path}")
        else:
            plt.show()
            
        return label_data, unique_labels
        
    except Exception as e:
        print(f"❌ 读取文件时出错: {e}")
        return None, None

def main():
    """主函数"""
    # 文件路径
    tif_path = "./data/sub_ground_truth_shifted.tif"
    save_path = "./visualizations/ground_truth_visualization.png"
    
    # 确保输出目录存在
    Path("./visualizations").mkdir(exist_ok=True)
    
    print("🎯 开始可视化 Ground Truth 标签...")
    print(f"📁 输入文件: {tif_path}")
    print(f"💾 输出文件: {save_path}")
    print("-" * 50)
    
    # 执行可视化
    label_data, unique_labels = visualize_ground_truth(tif_path, save_path)
    
    if label_data is not None:
        print("-" * 50)
        print("🎉 可视化完成！")
        
        # 打印统计信息
        print(f"\n📈 标签统计:")
        for label in unique_labels:
            count = np.sum(label_data == label)
            percentage = count / label_data.size * 100
            print(f"   标签 {label}: {count:,} 像素 ({percentage:.2f}%)")

if __name__ == "__main__":
    main()