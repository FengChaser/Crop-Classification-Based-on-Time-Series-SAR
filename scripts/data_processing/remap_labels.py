# -*- coding: utf-8 -*-
"""
标签重映射脚本
将原始的不连续标签值重新映射为连续的标签值
原始标签: [0, 1, 2, 3, 4, 6, 8, 10, 12] -> 新标签: [0, 1, 2, 3, 4, 5, 6, 7, 8]
"""

import os
import numpy as np
import glob
from tqdm import tqdm
import shutil
from collections import Counter

def create_label_mapping():
    """创建标签映射字典"""
    # 原始标签值（基于之前的分析结果）
    original_labels = [0, 1, 2, 3, 4, 6, 8, 10, 12]
    
    # 新的连续标签值
    new_labels = list(range(len(original_labels)))  # [0, 1, 2, 3, 4, 5, 6, 7, 8]
    
    # 创建映射字典
    label_mapping = dict(zip(original_labels, new_labels))
    
    print("标签映射关系:")
    for orig, new in label_mapping.items():
        print(f"  原始标签 {orig:2d} -> 新标签 {new}")
    
    return label_mapping

def remap_single_label_file(input_path, output_path, label_mapping):
    """重映射单个标签文件"""
    try:
        # 加载原始标签
        original_label = np.load(input_path)
        
        # 创建新标签数组
        remapped_label = np.zeros_like(original_label)
        
        # 应用映射
        for orig_val, new_val in label_mapping.items():
            mask = (original_label == orig_val)
            remapped_label[mask] = new_val
        
        # 保存重映射后的标签
        np.save(output_path, remapped_label)
        
        return True, None
        
    except Exception as e:
        return False, str(e)

def remap_all_labels(input_dir, output_dir, label_mapping, backup=True):
    """重映射所有标签文件"""
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 如果需要备份，创建备份目录
    if backup:
        backup_dir = input_dir + "_backup"
        if not os.path.exists(backup_dir):
            print(f"创建备份目录: {backup_dir}")
            shutil.copytree(input_dir, backup_dir)
            print("原始标签文件已备份")
        else:
            print(f"备份目录已存在: {backup_dir}")
    
    # 获取所有标签文件
    label_files = glob.glob(os.path.join(input_dir, "*.npy"))
    print(f"找到 {len(label_files)} 个标签文件")
    
    if len(label_files) == 0:
        print("未找到标签文件！")
        return False
    
    # 统计信息
    success_count = 0
    error_count = 0
    error_files = []
    
    # 处理每个文件
    print("开始重映射标签文件...")
    for input_path in tqdm(label_files, desc="重映射进度"):
        filename = os.path.basename(input_path)
        output_path = os.path.join(output_dir, filename)
        
        success, error_msg = remap_single_label_file(input_path, output_path, label_mapping)
        
        if success:
            success_count += 1
        else:
            error_count += 1
            error_files.append((filename, error_msg))
    
    # 输出统计结果
    print(f"\n=== 重映射完成 ===")
    print(f"成功处理: {success_count} 个文件")
    print(f"处理失败: {error_count} 个文件")
    
    if error_files:
        print(f"\n失败的文件:")
        for filename, error_msg in error_files[:10]:  # 只显示前10个错误
            print(f"  {filename}: {error_msg}")
        if len(error_files) > 10:
            print(f"  ... 还有 {len(error_files) - 10} 个错误文件")
    
    return error_count == 0

def verify_remapping(original_dir, remapped_dir, label_mapping):
    """验证重映射结果"""
    print(f"\n=== 验证重映射结果 ===")
    
    # 获取几个样本文件进行验证
    original_files = glob.glob(os.path.join(original_dir, "*.npy"))
    sample_files = original_files[:5]  # 验证前5个文件
    
    for orig_path in sample_files:
        filename = os.path.basename(orig_path)
        remapped_path = os.path.join(remapped_dir, filename)
        
        if not os.path.exists(remapped_path):
            print(f"错误: 重映射文件不存在 {filename}")
            continue
        
        try:
            # 加载原始和重映射后的标签
            orig_label = np.load(orig_path)
            remapped_label = np.load(remapped_path)
            
            print(f"\n文件: {filename}")
            print(f"  形状: {orig_label.shape} -> {remapped_label.shape}")
            print(f"  原始唯一值: {sorted(np.unique(orig_label).tolist())}")
            print(f"  重映射唯一值: {sorted(np.unique(remapped_label).tolist())}")
            
            # 验证映射是否正确
            mapping_correct = True
            for orig_val, new_val in label_mapping.items():
                orig_mask = (orig_label == orig_val)
                if np.any(orig_mask):
                    remapped_vals = np.unique(remapped_label[orig_mask])
                    if len(remapped_vals) != 1 or remapped_vals[0] != new_val:
                        mapping_correct = False
                        print(f"  错误: 原始值 {orig_val} 映射不正确")
            
            if mapping_correct:
                print(f"  ✓ 映射正确")
            else:
                print(f"  ✗ 映射错误")
                
        except Exception as e:
            print(f"  验证文件 {filename} 时出错: {e}")

def analyze_remapped_labels(remapped_dir):
    """分析重映射后的标签分布"""
    print(f"\n=== 分析重映射后的标签分布 ===")
    
    label_files = glob.glob(os.path.join(remapped_dir, "*.npy"))
    
    if len(label_files) == 0:
        print("未找到重映射后的标签文件！")
        return
    
    all_labels = []
    split_stats = {'train': [], 'val': [], 'test': []}
    
    print("统计标签分布...")
    for file_path in tqdm(label_files[:100], desc="分析进度"):  # 分析前100个文件
        try:
            label = np.load(file_path)
            unique_vals = np.unique(label)
            all_labels.extend(unique_vals)
            
            # 根据文件名判断split
            filename = os.path.basename(file_path)
            if filename.startswith('train_'):
                split_stats['train'].extend(label.flatten())
            elif filename.startswith('val_'):
                split_stats['val'].extend(label.flatten())
            elif filename.startswith('test_'):
                split_stats['test'].extend(label.flatten())
                
        except Exception as e:
            print(f"分析文件 {file_path} 时出错: {e}")
    
    # 统计结果
    unique_labels = sorted(list(set(all_labels)))
    print(f"重映射后的唯一标签值: {unique_labels}")
    print(f"标签类别数: {len(unique_labels)}")
    print(f"标签范围: {min(unique_labels)} - {max(unique_labels)}")
    
    # 各split的分布
    for split_name, values in split_stats.items():
        if values:
            counter = Counter(values)
            total = len(values)
            print(f"\n{split_name.upper()} 集标签分布:")
            for label in unique_labels:
                count = counter.get(label, 0)
                percentage = count / total * 100 if total > 0 else 0
                print(f"  类别 {label}: {count:,} 像素 ({percentage:.2f}%)")

def main():
    """主函数
    
    注意: 此脚本已完成标签重映射任务。
    当前项目状态:
    - 原始标签和备份已删除
    - labels目录现在包含重映射后的连续标签值(0-8)
    - 此脚本保留用于参考和未来可能的重映射需求
    """
    # 配置路径
    input_dir = r"d:\Feng\SAR\project\dataset_crop\labels"  # 现在包含重映射后的标签
    output_dir = r"d:\Feng\SAR\project\dataset_crop\labels_remapped"  # 历史输出目录
    
    print("=== SAR作物标签重映射工具 ===")
    print("注意: 标签重映射已完成，当前labels目录包含重映射后的标签")
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    
    # 创建标签映射
    label_mapping = create_label_mapping()
    
    # 执行重映射
    success = remap_all_labels(input_dir, output_dir, label_mapping, backup=True)
    
    if success:
        print("\n✓ 所有标签文件重映射成功！")
        
        # 验证重映射结果
        verify_remapping(input_dir, output_dir, label_mapping)
        
        # 分析重映射后的标签分布
        analyze_remapped_labels(output_dir)
        
        print(f"\n=== 完成 ===")
        print(f"重映射后的标签文件保存在: {output_dir}")
        print(f"原始标签文件备份在: {input_dir}_backup")
        
    else:
        print("\n✗ 标签重映射过程中出现错误，请检查日志")

if __name__ == '__main__':
    main()