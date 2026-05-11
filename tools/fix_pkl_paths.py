#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
修复 pkl 文件中的 Windows 绝对路径，转换为容器内可用的相对路径

使用方法：
    python tools/fix_pkl_paths.py --pkl-file /workspace/data/ada_track_infos_train.pkl --data-root /workspace/data
"""

import argparse
import mmcv
import os
from os import path as osp


def convert_windows_path_to_container_path(data_path, data_root):
    """
    将 Windows 绝对路径转换为容器内的相对路径
    
    Args:
        data_path (str): Windows 绝对路径，如 D:/BaiduNetdiskDownload/JPEGImages/trainuav/xxx.jpg
        data_root (str): 容器内的数据根目录，如 /workspace/data
    
    Returns:
        str: 容器内的相对路径，如 trainuav/xxx.jpg
    """
    # 检查是否是 Windows 路径（包含盘符）
    is_windows_path = False
    if len(data_path) >= 2 and data_path[1] == ':' and data_path[0].isalpha():
        is_windows_path = True
    
    if is_windows_path:
        # 转换为 Unix 风格路径
        parts = data_path.replace('\\', '/').split('/')
        # 移除空部分和驱动盘符
        filtered_parts = []
        for p in parts:
            if p and p != '':
                # 跳过驱动盘符如 'E:'
                if not (len(p) == 2 and p[1] == ':' and p[0].isalpha()):
                    filtered_parts.append(p)
        parts = filtered_parts
        
        # 提取文件名
        filename = parts[-1] if parts else ''
        
        # 查找 trainuav 或 valuav 目录
        subdir = None
        if 'trainuav' in parts:
            subdir = 'trainuav'
        elif 'valuav' in parts:
            subdir = 'valuav'
        elif 'JPEGImages' in parts:
            # 查找最后一个 JPEGImages 出现的位置
            jpeg_indices = [i for i, p in enumerate(parts) if p == 'JPEGImages']
            if jpeg_indices:
                jpeg_idx = jpeg_indices[-1]
                # 检查 JPEGImages 后面的部分
                if jpeg_idx + 1 < len(parts):
                    next_part = parts[jpeg_idx + 1]
                    if next_part in ['trainuav', 'valuav']:
                        subdir = next_part
                    else:
                        # 在剩余部分中搜索
                        remaining = parts[jpeg_idx + 1:]
                        if 'trainuav' in remaining:
                            subdir = 'trainuav'
                        elif 'valuav' in remaining:
                            subdir = 'valuav'
        
        # 构建容器路径
        if subdir and filename:
            # 返回相对路径（相对于 data_root）
            return osp.join(subdir, filename)
        elif filename:
            # 默认使用 trainuav
            return osp.join('trainuav', filename)
    
    # 如果不是 Windows 路径，检查是否已经是容器路径
    if data_root and data_path.startswith(data_root):
        # 已经是容器路径，返回相对路径
        return osp.relpath(data_path, data_root)
    
    # 如果已经是相对路径，直接返回
    if not osp.isabs(data_path):
        return data_path
    
    # 其他情况，返回原路径（可能会失败，但至少不会破坏）
    return data_path


def fix_pkl_paths(pkl_file, data_root, output_file=None):
    """
    修复 pkl 文件中的路径
    
    Args:
        pkl_file (str): 输入的 pkl 文件路径
        data_root (str): 数据根目录（容器内的路径）
        output_file (str): 输出文件路径，如果为 None 则覆盖原文件
    """
    print(f"加载 pkl 文件: {pkl_file}")
    data = mmcv.load(pkl_file)
    
    if 'infos' not in data:
        print("错误: pkl 文件格式不正确，缺少 'infos' 键")
        return
    
    infos = data['infos']
    total = len(infos)
    fixed_count = 0
    
    print(f"开始处理 {total} 条记录...")
    
    for idx, info in enumerate(infos):
        # 修复相机路径
        if 'cams' in info:
            for cam_type, cam_info in info['cams'].items():
                if 'data_path' in cam_info:
                    old_path = cam_info['data_path']
                    new_path = convert_windows_path_to_container_path(old_path, data_root)
                    if old_path != new_path:
                        cam_info['data_path'] = new_path
                        fixed_count += 1
                        if (idx + 1) % 100 == 0:
                            print(f"  处理进度: {idx + 1}/{total}, 已修复: {fixed_count}")
        
        # 修复 LiDAR 路径
        if 'lidar_path' in info:
            old_path = info['lidar_path']
            new_path = convert_windows_path_to_container_path(old_path, data_root)
            if old_path != new_path:
                info['lidar_path'] = new_path
                fixed_count += 1
        
        # 修复 sweeps 中的路径
        if 'sweeps' in info:
            for sweep in info['sweeps']:
                if 'data_path' in sweep:
                    old_path = sweep['data_path']
                    new_path = convert_windows_path_to_container_path(old_path, data_root)
                    if old_path != new_path:
                        sweep['data_path'] = new_path
                        fixed_count += 1
        
        # 修复 radars 中的路径
        if 'radars' in info:
            for radar_name, radar_sweeps in info['radars'].items():
                for sweep in radar_sweeps:
                    if 'data_path' in sweep:
                        old_path = sweep['data_path']
                        new_path = convert_windows_path_to_container_path(old_path, data_root)
                        if old_path != new_path:
                            sweep['data_path'] = new_path
                            fixed_count += 1
    
    print(f"\n处理完成！共修复 {fixed_count} 条路径")
    
    # 保存修复后的文件
    if output_file is None:
        output_file = pkl_file
    
    print(f"保存到: {output_file}")
    mmcv.dump(data, output_file)
    print("完成！")


def main():
    parser = argparse.ArgumentParser(description='修复 pkl 文件中的 Windows 路径')
    parser.add_argument('--pkl-file', type=str, required=True,
                        help='输入的 pkl 文件路径')
    parser.add_argument('--data-root', type=str, default='/workspace/data',
                        help='数据根目录（容器内的路径），默认: /workspace/data')
    parser.add_argument('--output', type=str, default=None,
                        help='输出文件路径，如果未指定则覆盖原文件')
    
    args = parser.parse_args()
    
    if not osp.exists(args.pkl_file):
        print(f"错误: 文件不存在: {args.pkl_file}")
        return
    
    fix_pkl_paths(args.pkl_file, args.data_root, args.output)


if __name__ == '__main__':
    main()

