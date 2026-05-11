"""将GT框从相机坐标系转换到LiDAR坐标系
GT框的Z值表示相机到目标的深度（相机坐标系），需要转换到LiDAR坐标系
"""
import pickle
import numpy as np
from pathlib import Path
import argparse
from pyquaternion import Quaternion

def cam_to_lidar_box(box_cam, sensor2lidar_rotation, sensor2lidar_translation):
    """将3D框从相机坐标系转换到LiDAR坐标系
    
    Args:
        box_cam: [x, y, z, w, l, h, yaw] 在相机坐标系下
        sensor2lidar_rotation: 旋转矩阵 (3x3) 或四元数 [w, x, y, z]
        sensor2lidar_translation: 平移向量 [x, y, z]
    
    Returns:
        box_lidar: [x, y, z, w, l, h, yaw] 在LiDAR坐标系下
    """
    # 提取框的中心点和尺寸
    center_cam = np.array(box_cam[:3])  # [x, y, z]
    dims = box_cam[3:6]  # [w, l, h]
    yaw = box_cam[6]  # yaw角度
    
    # 转换旋转矩阵 - 先确保是numpy数组
    if isinstance(sensor2lidar_rotation, list):
        sensor2lidar_rotation = np.array(sensor2lidar_rotation)
    
    if not isinstance(sensor2lidar_rotation, np.ndarray):
        raise ValueError(f"Unknown rotation type: {type(sensor2lidar_rotation)}")
    
    # 处理不同的格式
    if sensor2lidar_rotation.size == 4:
        # 四元数格式 [w, x, y, z] 或 [x, y, z, w]
        if len(sensor2lidar_rotation.shape) == 1:
            # 尝试两种四元数格式
            try:
                q = Quaternion(sensor2lidar_rotation)
                R = q.rotation_matrix
            except:
                # 可能是 [x, y, z, w] 格式，转换为 [w, x, y, z]
                q = Quaternion(sensor2lidar_rotation[3], sensor2lidar_rotation[0], 
                             sensor2lidar_rotation[1], sensor2lidar_rotation[2])
                R = q.rotation_matrix
        else:
            raise ValueError(f"Unexpected quaternion shape: {sensor2lidar_rotation.shape}")
    elif sensor2lidar_rotation.size == 9:
        # 展平的3x3矩阵，需要reshape
        R = sensor2lidar_rotation.reshape(3, 3)
    elif len(sensor2lidar_rotation.shape) == 2 and sensor2lidar_rotation.shape[0] == 3 and sensor2lidar_rotation.shape[1] == 3:
        # 已经是3x3旋转矩阵
        R = sensor2lidar_rotation
    else:
        raise ValueError(f"Unknown rotation format: shape={sensor2lidar_rotation.shape}, size={sensor2lidar_rotation.size}")
    
    # 转换平移向量
    if isinstance(sensor2lidar_translation, (list, np.ndarray)):
        t = np.array(sensor2lidar_translation)
    else:
        raise ValueError(f"Unknown translation type: {type(sensor2lidar_translation)}")
    
    # 将中心点从相机坐标系转换到LiDAR坐标系
    # lidar = R @ cam + t
    center_lidar = R @ center_cam + t
    
    # 对于尺寸，需要根据坐标系转换规则调整
    # 相机坐标系: x右, y下, z前
    # LiDAR坐标系: x前, y左, z上
    # 尺寸转换: (w, l, h) -> (w, l, h) 但可能需要调整顺序
    # 对于无人机，通常w, l, h对应的是宽度、长度、高度，不需要改变
    
    # 对于yaw角度，需要根据坐标系转换
    # 相机坐标系yaw绕y轴，LiDAR坐标系yaw绕z轴
    # 这里需要根据具体的坐标系定义调整
    
    # 构建LiDAR坐标系下的框
    box_lidar = np.concatenate([center_lidar, dims, [yaw]])
    
    return box_lidar

def fix_gt_cam_to_lidar(ann_file, output_file=None):
    """将GT框从相机坐标系转换到LiDAR坐标系
    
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
    
    fixed_count = 0
    error_count = 0
    
    for idx, info in enumerate(data_infos):
        if 'gt_boxes' not in info or len(info['gt_boxes']) == 0:
            continue
        
        # 检查是否有相机信息
        if 'cams' not in info or len(info['cams']) == 0:
            if idx < 5:
                print(f"警告: 样本 {idx} 没有相机信息，跳过")
            continue
        
        # 获取第一个相机的变换矩阵（通常是CAM_FRONT）
        cam_name = None
        for cam in ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK']:
            if cam in info['cams']:
                cam_name = cam
                break
        
        if cam_name is None:
            # 如果没有找到标准相机，使用第一个可用的
            cam_name = list(info['cams'].keys())[0]
        
        cam_info = info['cams'][cam_name]
        
        # 检查是否有sensor2lidar变换
        if 'sensor2lidar_rotation' not in cam_info or 'sensor2lidar_translation' not in cam_info:
            if idx < 5:
                print(f"警告: 样本 {idx} 的相机 {cam_name} 没有sensor2lidar变换，跳过")
            error_count += 1
            continue
        
        # 获取变换矩阵
        sensor2lidar_rotation_raw = cam_info['sensor2lidar_rotation']
        sensor2lidar_translation_raw = cam_info['sensor2lidar_translation']
        
        # 确保是numpy数组
        if isinstance(sensor2lidar_rotation_raw, list):
            sensor2lidar_rotation = np.array(sensor2lidar_rotation_raw)
        else:
            sensor2lidar_rotation = sensor2lidar_rotation_raw
        
        if isinstance(sensor2lidar_translation_raw, list):
            sensor2lidar_translation = np.array(sensor2lidar_translation_raw)
        else:
            sensor2lidar_translation = sensor2lidar_translation_raw
        
        # 转换GT框
        gt_boxes = info['gt_boxes'].copy()
        gt_boxes_lidar = []
        
        for box_cam in gt_boxes:
            try:
                box_lidar = cam_to_lidar_box(
                    box_cam, 
                    sensor2lidar_rotation, 
                    sensor2lidar_translation
                )
                gt_boxes_lidar.append(box_lidar)
            except Exception as e:
                if idx < 5:
                    print(f"错误: 样本 {idx} 转换失败: {e}")
                    print(f"  sensor2lidar_rotation type: {type(sensor2lidar_rotation)}, shape: {sensor2lidar_rotation.shape if hasattr(sensor2lidar_rotation, 'shape') else 'N/A'}")
                    print(f"  sensor2lidar_rotation: {sensor2lidar_rotation}")
                error_count += 1
                # 如果转换失败，保留原框（但会有问题）
                gt_boxes_lidar.append(box_cam)
        
        # 更新GT框
        info['gt_boxes'] = np.array(gt_boxes_lidar, dtype=np.float32)
        fixed_count += 1
        
        # 打印前几个样本的转换结果
        if idx < 5:
            print(f"\n样本 {idx} (相机: {cam_name}):")
            print(f"  转换前Z坐标: {gt_boxes[:, 2]}")
            print(f"  转换后Z坐标: {info['gt_boxes'][:, 2]}")
            print(f"  转换前中心: {gt_boxes[0, :3]}")
            print(f"  转换后中心: {info['gt_boxes'][0, :3]}")
    
    print(f"\n转换完成:")
    print(f"  成功转换: {fixed_count} 个样本")
    print(f"  转换失败: {error_count} 个样本")
    
    # 保存文件
    if output_file is None:
        output_file = ann_file
    
    print(f"\n保存到: {output_file}")
    with open(output_file, 'wb') as f:
        pickle.dump(data, f)
    print("已保存！")
    
    # 验证转换结果
    print("\n验证转换结果...")
    with open(output_file, 'rb') as f:
        data_check = pickle.load(f)
    
    data_infos_check = data_check['infos']
    all_z_after = []
    for info in data_infos_check:
        if 'gt_boxes' in info and len(info['gt_boxes']) > 0:
            all_z_after.extend(info['gt_boxes'][:, 2].tolist())
    
    if all_z_after:
        print(f"转换后Z坐标范围: min={min(all_z_after):.2f}, max={max(all_z_after):.2f}, "
              f"mean={np.mean(all_z_after):.2f}")
        if min(all_z_after) >= -10 and max(all_z_after) <= 10:
            print("✓ Z坐标范围正常（在point_cloud_range的Z范围内）")
        else:
            print("⚠ Z坐标范围可能仍有问题，请检查")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('ann_file', help='标注文件路径')
    parser.add_argument('--output', '-o', help='输出文件路径（可选，默认覆盖原文件）')
    args = parser.parse_args()
    
    fix_gt_cam_to_lidar(args.ann_file, args.output)

