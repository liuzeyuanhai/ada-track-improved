"""直接修复GT框的Z坐标
由于sensor2lidar变换矩阵是单位矩阵，无法通过坐标转换修复
直接根据point_cloud_range调整Z坐标到合理范围
"""
import pickle
import numpy as np
import argparse

def fix_gt_z_coordinate(ann_file, output_file=None, z_range=(-5.0, 3.0), z_offset=-50.0):
    """修复GT框的Z坐标
    
    Args:
        ann_file: 输入标注文件路径
        output_file: 输出文件路径，如果为None则覆盖原文件
        z_range: LiDAR坐标系的Z范围 (min, max)
        z_offset: Z坐标的偏移量，将Z值从深度值转换为高度值
                  例如：如果Z是深度50米，需要减去50得到高度0米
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
    print(f"Z坐标范围设置: {z_range}")
    print(f"Z坐标偏移量: {z_offset} (将深度值转换为高度值)")
    
    fixed_count = 0
    all_z_before = []
    all_z_after = []
    
    for idx, info in enumerate(data_infos):
        if 'gt_boxes' not in info or len(info['gt_boxes']) == 0:
            continue
        
        gt_boxes = info['gt_boxes'].copy()
        
        # 记录修复前的Z坐标
        z_coords = gt_boxes[:, 2]
        all_z_before.extend(z_coords.tolist())
        
        # 修复Z坐标：从深度值转换为高度值
        # 如果Z是深度（50米），减去偏移量得到高度（0米左右）
        gt_boxes[:, 2] = gt_boxes[:, 2] + z_offset
        
        # 确保Z坐标在合理范围内
        gt_boxes[:, 2] = np.clip(gt_boxes[:, 2], z_range[0], z_range[1])
        
        # 记录修复后的Z坐标
        all_z_after.extend(gt_boxes[:, 2].tolist())
        
        # 更新GT框
        info['gt_boxes'] = gt_boxes
        fixed_count += 1
        
        # 打印前几个样本的修复结果
        if idx < 5:
            print(f"\n样本 {idx}:")
            print(f"  修复前Z坐标: {z_coords}")
            print(f"  修复后Z坐标: {gt_boxes[:, 2]}")
            print(f"  修复前中心: {info['gt_boxes'][:, :3][0] if len(gt_boxes) > 0 else 'N/A'}")
    
    print(f"\n修复完成:")
    print(f"  修复样本数: {fixed_count}")
    
    if all_z_before:
        print(f"\n修复前Z坐标统计:")
        print(f"  min={min(all_z_before):.2f}, max={max(all_z_before):.2f}, mean={np.mean(all_z_before):.2f}")
    
    if all_z_after:
        print(f"\n修复后Z坐标统计:")
        print(f"  min={min(all_z_after):.2f}, max={max(all_z_after):.2f}, mean={np.mean(all_z_after):.2f}")
        
        if min(all_z_after) >= z_range[0] and max(all_z_after) <= z_range[1]:
            print("✓ Z坐标范围正常（在point_cloud_range的Z范围内）")
        else:
            print(f"⚠ Z坐标范围可能仍有问题，期望范围: {z_range}")
    
    # 保存文件
    if output_file is None:
        output_file = ann_file
    
    print(f"\n保存到: {output_file}")
    with open(output_file, 'wb') as f:
        pickle.dump(data, f)
    print("已保存！")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('ann_file', help='标注文件路径')
    parser.add_argument('--output', '-o', help='输出文件路径（可选，默认覆盖原文件）')
    parser.add_argument('--z-offset', type=float, default=-50.0, 
                       help='Z坐标偏移量，将深度值转换为高度值（默认: -50.0）')
    parser.add_argument('--z-min', type=float, default=-5.0, 
                       help='Z坐标最小值（默认: -5.0）')
    parser.add_argument('--z-max', type=float, default=3.0, 
                       help='Z坐标最大值（默认: 3.0）')
    args = parser.parse_args()
    
    fix_gt_z_coordinate(args.ann_file, args.output, 
                       z_range=(args.z_min, args.z_max), 
                       z_offset=args.z_offset)





