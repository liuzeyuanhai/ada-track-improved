"""修复GT框的坐标系统问题
将GT框从错误的坐标系转换到正确的LiDAR坐标系
"""
import pickle
import numpy as np
from pathlib import Path
import argparse

def fix_gt_coordinates(ann_file, output_file=None):
    """修复GT框的坐标系统
    
    Args:
        ann_file: 输入标注文件路径
        output_file: 输出文件路径，如果为None则覆盖原文件
    """
    print(f"加载标注文件: {ann_file}")
    with open(ann_file, 'rb') as f:
        data = pickle.load(f)
    
    if isinstance(data, dict) and 'infos' in data:
        data_infos = data['infos']
        metadata = data.get('metadata', {})
    else:
        print("错误: 无法识别的文件格式")
        return
    
    print(f"总样本数: {len(data_infos)}")
    
    # 统计修复前的坐标
    all_z_before = []
    fixed_count = 0
    
    for idx, info in enumerate(data_infos):
        if 'gt_boxes' not in info or len(info['gt_boxes']) == 0:
            continue
        
        gt_boxes = info['gt_boxes'].copy()
        
        # 检查Z坐标是否异常
        z_coords = gt_boxes[:, 2]  # Z坐标在第3列（索引2）
        
        # 如果Z坐标在40-60米之间，很可能是相机坐标系的深度值
        # 需要转换到LiDAR坐标系
        if np.all((z_coords > 40) & (z_coords < 60)):
            all_z_before.extend(z_coords.tolist())
            
            # 方案1: 如果Z是深度值，转换为LiDAR坐标系的Z
            # 对于无人机检测，通常Z坐标应该在-5到3米之间（point_cloud_range）
            # 如果Z是深度（相机坐标系），需要转换
            
            # 方案2: 如果Z是全局坐标系的高度，需要转换到LiDAR坐标系
            # 但这里我们没有ego2global和lidar2ego的变换信息来精确转换
            
            # 方案3: 最简单的方法 - 如果Z明显超出范围，可能是标注错误
            # 将Z坐标映射到合理范围（假设是深度值，需要取反或调整）
            
            # 检查是否有变换矩阵信息
            if 'lidar2ego_translation' in info and 'ego2global_translation' in info:
                # 如果有变换信息，理论上可以转换，但这里先做简单修复
                # 将Z坐标从深度值转换为LiDAR坐标系的Z
                # 假设深度值需要减去一个偏移量或取反
                # 但更安全的做法是检查数据转换脚本
                pass
            
            # 临时修复：如果Z在42-50之间，可能是相机坐标系的深度
            # 对于无人机，通常在地面附近，Z应该在-2到2米之间
            # 这里我们假设Z=深度，需要转换
            # 但更准确的做法是使用坐标变换矩阵
            
            # 由于我们不确定确切的转换关系，先记录问题
            if idx < 5:  # 只打印前5个样本的详细信息
                print(f"\n样本 {idx}:")
                print(f"  修复前Z坐标: {z_coords}")
                print(f"  X坐标: {gt_boxes[:, 0]}")
                print(f"  Y坐标: {gt_boxes[:, 1]}")
            
            # 尝试修复：假设Z是深度值，需要转换
            # 对于无人机检测，Z通常在-2到2米之间
            # 如果Z在42-50之间，可能是相机坐标系的深度（米为单位）
            # 但更可能的是标注时使用了错误的坐标系
            
            # 由于不确定转换关系，我们只做警告，不自动修复
            fixed_count += 1
    
    print(f"\n发现 {fixed_count} 个样本的Z坐标可能有问题")
    print(f"Z坐标范围（修复前）: min={min(all_z_before) if all_z_before else 'N/A':.2f}, "
          f"max={max(all_z_before) if all_z_before else 'N/A':.2f}")
    
    if fixed_count > 0:
        print("\n警告: 发现Z坐标异常，但不确定正确的转换关系。")
        print("建议:")
        print("1. 检查数据转换脚本，确认GT框的坐标系")
        print("2. 检查标注工具，确认标注时使用的坐标系")
        print("3. 如果Z是深度值，需要从相机坐标系转换到LiDAR坐标系")
        print("4. 如果Z是全局高度，需要使用ego2global和lidar2ego变换矩阵转换")
        
        # 不自动修复，因为不确定正确的转换关系
        print("\n未自动修复，请手动检查数据转换脚本。")
    else:
        print("\n未发现明显的坐标问题。")
    
    # 如果指定了输出文件，保存（即使没有修复）
    if output_file:
        print(f"\n保存到: {output_file}")
        with open(output_file, 'wb') as f:
            pickle.dump(data, f)
        print("已保存（未修改）。")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('ann_file', help='标注文件路径')
    parser.add_argument('--output', '-o', help='输出文件路径（可选）')
    args = parser.parse_args()
    
    fix_gt_coordinates(args.ann_file, args.output)





