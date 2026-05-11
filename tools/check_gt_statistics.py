"""检查GT标注的统计信息，诊断数据质量问题"""
import pickle
import numpy as np
from pathlib import Path

def check_gt_statistics(ann_file):
    """检查GT标注的统计信息"""
    print(f"加载标注文件: {ann_file}")
    with open(ann_file, 'rb') as f:
        data = pickle.load(f)
    
    # 处理不同的数据结构
    if isinstance(data, dict):
        if 'infos' in data:
            data_infos = data['infos']
            print(f"找到 'infos' 键，包含 {len(data_infos)} 个样本")
            if 'metadata' in data:
                print(f"元数据版本: {data.get('metadata', {}).get('version', 'N/A')}")
        else:
            # 可能是直接的字典列表
            data_infos = list(data.values()) if data else []
            print(f"字典结构，包含 {len(data_infos)} 个样本")
    elif isinstance(data, list):
        data_infos = data
        print(f"列表结构，包含 {len(data_infos)} 个样本")
    else:
        print(f"未知数据结构: {type(data)}")
        return
    
    print(f"总样本数: {len(data_infos)}")
    
    # 先检查第一个样本的键，了解数据结构
    if len(data_infos) > 0:
        first_info = data_infos[0]
        if isinstance(first_info, dict):
            print(f"\n第一个样本的键: {list(first_info.keys())[:20]}")
            print(f"第一个样本的部分内容:")
            for key, value in list(first_info.items())[:15]:
                if isinstance(value, (list, np.ndarray)):
                    if isinstance(value, np.ndarray):
                        print(f"  {key}: type={type(value)}, shape={value.shape}, dtype={value.dtype}")
                    else:
                        print(f"  {key}: type={type(value)}, length={len(value)}")
                elif isinstance(value, dict):
                    print(f"  {key}: type=dict, keys={list(value.keys())[:10]}")
                else:
                    print(f"  {key}: type={type(value)}, value={str(value)[:100]}")
        else:
            print(f"第一个样本类型: {type(first_info)}")
    
    # 统计GT框信息 - 尝试多个可能的键名
    all_boxes = []
    all_centers = []
    all_sizes = []
    all_angles = []
    num_samples_with_gt = 0
    
    for idx, info in enumerate(data_infos):
        if not isinstance(info, dict):
            continue
            
        boxes = None
        # 尝试不同的键名
        if 'gt_bboxes_3d' in info:
            boxes = info['gt_bboxes_3d']
        elif 'gt_boxes' in info:
            boxes = info['gt_boxes']
        elif 'ann_info' in info:
            if isinstance(info['ann_info'], dict):
                if 'gt_bboxes_3d' in info['ann_info']:
                    boxes = info['ann_info']['gt_bboxes_3d']
                elif 'gt_boxes' in info['ann_info']:
                    boxes = info['ann_info']['gt_boxes']
        
        if boxes is not None:
            # 处理不同的数据格式
            if isinstance(boxes, np.ndarray):
                if len(boxes.shape) == 2 and boxes.shape[0] > 0:
                    boxes = boxes
                elif len(boxes.shape) == 1 and len(boxes) >= 7:
                    boxes = boxes.reshape(1, -1)
                else:
                    continue
            elif isinstance(boxes, list):
                if len(boxes) > 0:
                    boxes = np.array(boxes)
                else:
                    continue
            else:
                continue
            
            if len(boxes) > 0:
                num_samples_with_gt += 1
                for box in boxes:
                    # box格式: [x, y, z, w, l, h, yaw] 或 [x, y, z, w, l, h, yaw, vx, vy]
                    if len(box) >= 7:
                        x, y, z = box[0], box[1], box[2]
                        w, l, h = box[3], box[4], box[5]
                        yaw = box[6]
                        
                        all_boxes.append(box)
                        all_centers.append([x, y, z])
                        all_sizes.append([w, l, h])
                        all_angles.append(yaw)
    
    print(f"\n有GT标注的样本数: {num_samples_with_gt}")
    print(f"总GT框数: {len(all_boxes)}")
    
    if len(all_boxes) == 0:
        print("警告: 没有找到任何GT框！")
        return
    
    all_centers = np.array(all_centers)
    all_sizes = np.array(all_sizes)
    all_angles = np.array(all_angles)
    
    print("\n=== 中心点坐标统计 (x, y, z) ===")
    print(f"X坐标: min={all_centers[:, 0].min():.2f}, max={all_centers[:, 0].max():.2f}, "
          f"mean={all_centers[:, 0].mean():.2f}, std={all_centers[:, 0].std():.2f}")
    print(f"Y坐标: min={all_centers[:, 1].min():.2f}, max={all_centers[:, 1].max():.2f}, "
          f"mean={all_centers[:, 1].mean():.2f}, std={all_centers[:, 1].std():.2f}")
    print(f"Z坐标: min={all_centers[:, 2].min():.2f}, max={all_centers[:, 2].max():.2f}, "
          f"mean={all_centers[:, 2].mean():.2f}, std={all_centers[:, 2].std():.2f}")
    
    print("\n=== 尺寸统计 (w, l, h) ===")
    print(f"宽度W: min={all_sizes[:, 0].min():.2f}, max={all_sizes[:, 0].max():.2f}, "
          f"mean={all_sizes[:, 0].mean():.2f}, std={all_sizes[:, 0].std():.2f}")
    print(f"长度L: min={all_sizes[:, 1].min():.2f}, max={all_sizes[:, 1].max():.2f}, "
          f"mean={all_sizes[:, 1].mean():.2f}, std={all_sizes[:, 1].std():.2f}")
    print(f"高度H: min={all_sizes[:, 2].min():.2f}, max={all_sizes[:, 2].max():.2f}, "
          f"mean={all_sizes[:, 2].mean():.2f}, std={all_sizes[:, 2].std():.2f}")
    
    print("\n=== 角度统计 (yaw) ===")
    print(f"Yaw角度: min={np.rad2deg(all_angles.min()):.2f}°, max={np.rad2deg(all_angles.max()):.2f}°, "
          f"mean={np.rad2deg(all_angles.mean()):.2f}°, std={np.rad2deg(all_angles.std()):.2f}°")
    
    # 检查异常值
    print("\n=== 异常值检查 ===")
    point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
    x_out = np.sum((all_centers[:, 0] < point_cloud_range[0]) | (all_centers[:, 0] > point_cloud_range[3]))
    y_out = np.sum((all_centers[:, 1] < point_cloud_range[1]) | (all_centers[:, 1] > point_cloud_range[4]))
    z_out = np.sum((all_centers[:, 2] < point_cloud_range[2]) | (all_centers[:, 2] > point_cloud_range[5]))
    
    print(f"超出点云范围的框数: X={x_out}, Y={y_out}, Z={z_out}")
    
    # 检查尺寸异常
    size_too_large = np.sum((all_sizes > 10).any(axis=1))
    size_too_small = np.sum((all_sizes < 0.1).any(axis=1))
    print(f"尺寸异常: 过大(>10m)={size_too_large}, 过小(<0.1m)={size_too_small}")
    
    # 检查距离分布
    distances = np.sqrt(all_centers[:, 0]**2 + all_centers[:, 1]**2)
    print(f"\n距离原点的距离: min={distances.min():.2f}m, max={distances.max():.2f}m, "
          f"mean={distances.mean():.2f}m")
    
    # 检查每个样本的框数
    boxes_per_sample = []
    for info in data_infos:
        if 'gt_bboxes_3d' in info:
            boxes_per_sample.append(len(info['gt_bboxes_3d']))
    
    if boxes_per_sample:
        boxes_per_sample = np.array(boxes_per_sample)
        print(f"\n每个样本的框数: min={boxes_per_sample.min()}, max={boxes_per_sample.max()}, "
              f"mean={boxes_per_sample.mean():.2f}, std={boxes_per_sample.std():.2f}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('ann_file', help='标注文件路径')
    parser.add_argument('--check-train', action='store_true', help='同时检查训练集')
    args = parser.parse_args()
    
    check_gt_statistics(args.ann_file)
    
    if args.check_train:
        # 尝试检查训练集
        train_file = args.ann_file.replace('val', 'train')
        if train_file != args.ann_file and Path(train_file).exists():
            print("\n" + "="*50)
            print("检查训练集标注文件:")
            check_gt_statistics(train_file)

