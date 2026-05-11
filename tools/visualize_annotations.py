# ------------------------------------------------------------------------
# ADA-Track
# Copyright (c) 2024 Shuxiao Ding. All Rights Reserved.
# ------------------------------------------------------------------------
# Script to visualize ground truth annotations and compare with predictions

import argparse
import os
import sys
import torch
import numpy as np
import cv2
from mmcv import Config
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.core.bbox import LiDARInstance3DBoxes
import mmcv
from os import path as osp

# Import plugin modules to register custom datasets
try:
    import plugin.track
    from plugin.track.datasets.nusc_track_dataset import NuScenesTrackDataset
    print("Successfully imported NuScenesTrackDataset")
except ImportError as e:
    print(f"Warning: Could not import plugin.track: {e}")
    # Try to add plugin directory to path
    workspace_dir = os.getcwd()
    if workspace_dir not in sys.path:
        sys.path.insert(0, workspace_dir)
    try:
        import plugin.track
        from plugin.track.datasets.nusc_track_dataset import NuScenesTrackDataset
        print("Successfully imported NuScenesTrackDataset after adding path")
    except ImportError as e2:
        print(f"Error: Still could not import: {e2}")

def draw_3d_box_on_image(img, box_3d, lidar2img, color=(0, 255, 0), thickness=2):
    """Draw 3D bounding box on image by projecting to 2D."""
    try:
        if lidar2img is None:
            return img
        
        # Convert to LiDARInstance3DBoxes if needed
        if isinstance(box_3d, torch.Tensor):
            box_dim = box_3d.shape[-1]
            if box_dim == 9:
                boxes = LiDARInstance3DBoxes(box_3d, box_dim=9)
            elif box_dim == 7:
                boxes = LiDARInstance3DBoxes(box_3d, box_dim=7)
            else:
                return img
        elif hasattr(box_3d, 'tensor'):
            boxes = box_3d
        else:
            return img
        
        # Get 3D box corners: (N, 8, 3) -> (8, 3) for single box
        corners_3d = boxes.corners.numpy() if isinstance(boxes.corners, torch.Tensor) else boxes.corners
        if corners_3d.ndim == 3:
            corners_3d = corners_3d[0]  # Take first box: (8, 3)
        
        # Project 3D corners to 2D
        corners_3d_homo = np.concatenate([corners_3d, np.ones((corners_3d.shape[0], 1))], axis=1)  # (8, 4)
        corners_2d_homo = (lidar2img @ corners_3d_homo.T).T  # (8, 4)
        corners_2d = corners_2d_homo[:, :2] / (corners_2d_homo[:, 2:3] + 1e-8)  # (8, 2)
        
        # Filter points behind camera
        valid = corners_2d_homo[:, 2] > 0
        if not valid.any():
            return img
        
        corners_2d = corners_2d[valid].astype(int)
        
        # Clip to image bounds
        H, W = img.shape[:2]
        corners_2d[:, 0] = np.clip(corners_2d[:, 0], 0, W - 1)
        corners_2d[:, 1] = np.clip(corners_2d[:, 1], 0, H - 1)
        
        # Draw box edges
        if len(corners_2d) >= 4:
            # Draw front face
            front_pts = corners_2d[:4]
            cv2.polylines(img, [front_pts], isClosed=True, color=color, thickness=thickness)
            
            # Draw back face if available
            if len(corners_2d) >= 8:
                back_pts = corners_2d[4:8]
                cv2.polylines(img, [back_pts], isClosed=True, color=color, thickness=thickness)
                # Draw lines connecting front and back
                for i in range(4):
                    if i < len(front_pts) and i < len(back_pts):
                        cv2.line(img, tuple(front_pts[i]), tuple(back_pts[i]), color, thickness)
    except Exception as e:
        print(f"Warning: Failed to draw 3D box: {e}")
    
    return img

def visualize_annotations(dataset, out_dir, num_samples=10):
    """Visualize ground truth annotations."""
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Visualizing {num_samples} samples...")
    
    for idx in range(min(num_samples, len(dataset))):
        # Get data sample
        data = dataset[idx]
        
        # Debug: print data keys
        if idx < 3:
            print(f"  Sample {idx+1} data keys: {list(data.keys())}")
            if 'gt_bboxes_3d' in data:
                gt_boxes = data['gt_bboxes_3d']
                print(f"    gt_bboxes_3d type: {type(gt_boxes)}")
                if hasattr(gt_boxes, 'tensor'):
                    print(f"    gt_bboxes_3d tensor shape: {gt_boxes.tensor.shape}")
                elif isinstance(gt_boxes, torch.Tensor):
                    print(f"    gt_bboxes_3d shape: {gt_boxes.shape}")
        
        # Get image
        if 'img' in data:
            imgs = data['img']
            # Handle DataContainer
            if hasattr(imgs, 'data'):
                imgs = imgs.data
            elif hasattr(imgs, '_data'):
                imgs = imgs._data
            
            if isinstance(imgs, list):
                imgs = imgs[0]
                if hasattr(imgs, 'data'):
                    imgs = imgs.data
            
            if isinstance(imgs, torch.Tensor):
                if imgs.dim() == 6:  # [B, T, num_cam, 3, H, W]
                    img_tensor = imgs[0, 0, 0]
                elif imgs.dim() == 5:  # [B, num_cam, 3, H, W]
                    img_tensor = imgs[0, 0]
                elif imgs.dim() == 4:  # [num_cam, 3, H, W]
                    img_tensor = imgs[0]
                else:
                    img_tensor = imgs
                
                img = img_tensor.cpu().numpy().transpose(1, 2, 0)
                mean = np.array([103.530, 116.280, 123.675])
                std = np.array([1.0, 1.0, 1.0])
                img = img * std + mean
                img = np.clip(img, 0, 255).astype(np.uint8)
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            else:
                print(f"  Sample {idx+1}: Cannot extract image")
                continue
        else:
            print(f"  Sample {idx+1}: No image found")
            continue
        
        # Get ground truth boxes - try multiple ways
        gt_boxes_3d = None
        gt_labels_3d = None
        
        # Method 1: Direct access
        if 'gt_bboxes_3d' in data:
            gt_boxes_3d = data['gt_bboxes_3d']
            if hasattr(gt_boxes_3d, 'tensor'):
                gt_boxes_3d = gt_boxes_3d.tensor
            elif hasattr(gt_boxes_3d, 'data'):
                gt_boxes_3d = gt_boxes_3d.data
                if hasattr(gt_boxes_3d, 'tensor'):
                    gt_boxes_3d = gt_boxes_3d.tensor
            if 'gt_labels_3d' in data:
                gt_labels_3d = data['gt_labels_3d']
                if isinstance(gt_labels_3d, torch.Tensor):
                    gt_labels_3d = gt_labels_3d.cpu().numpy()
                elif hasattr(gt_labels_3d, 'data'):
                    gt_labels_3d = gt_labels_3d.data
                    if isinstance(gt_labels_3d, torch.Tensor):
                        gt_labels_3d = gt_labels_3d.cpu().numpy()
        
        # Method 2: Get from dataset's raw data info
        if gt_boxes_3d is None or (isinstance(gt_boxes_3d, torch.Tensor) and gt_boxes_3d.numel() == 0):
            if hasattr(dataset, 'get_data_info'):
                raw_info = dataset.get_data_info(idx)
                if 'ann_info' in raw_info and 'gt_bboxes_3d' in raw_info['ann_info']:
                    gt_boxes_3d = raw_info['ann_info']['gt_bboxes_3d']
                    if hasattr(gt_boxes_3d, 'tensor'):
                        gt_boxes_3d = gt_boxes_3d.tensor
                    if 'gt_labels_3d' in raw_info['ann_info']:
                        gt_labels_3d = raw_info['ann_info']['gt_labels_3d']
        
        # Method 3: Get from dataset's data_infos directly (most reliable for test_mode)
        if gt_boxes_3d is None or (isinstance(gt_boxes_3d, torch.Tensor) and gt_boxes_3d.numel() == 0):
            if hasattr(dataset, 'data_infos') and idx < len(dataset.data_infos):
                info = dataset.data_infos[idx]
                if 'gt_boxes' in info:
                    gt_boxes_raw = info['gt_boxes']
                    if isinstance(gt_boxes_raw, np.ndarray) and len(gt_boxes_raw) > 0:
                        # Convert to LiDARInstance3DBoxes
                        from mmdet3d.core.bbox import LiDARInstance3DBoxes
                        # Check if boxes have velocity (9 dims) or not (7 dims)
                        box_dim = gt_boxes_raw.shape[-1] if gt_boxes_raw.ndim > 1 else 7
                        if gt_boxes_raw.ndim == 1:
                            gt_boxes_raw = gt_boxes_raw.reshape(1, -1)
                        
                        gt_boxes_3d = LiDARInstance3DBoxes(
                            gt_boxes_raw,
                            box_dim=box_dim,
                            origin=(0.5, 0.5, 0.5)
                        )
                        gt_boxes_3d = gt_boxes_3d.tensor
                        if 'gt_names' in info:
                            gt_names = info['gt_names']
                            if hasattr(dataset, 'CLASSES'):
                                gt_labels_3d = np.array([dataset.CLASSES.index(name) if name in dataset.CLASSES else -1 
                                                         for name in gt_names])
                            else:
                                # If no CLASSES, just use indices
                                gt_labels_3d = np.arange(len(gt_names))
        
        # Debug output
        if idx < 3:
            if gt_boxes_3d is not None:
                if isinstance(gt_boxes_3d, torch.Tensor):
                    print(f"    Found GT boxes: shape={gt_boxes_3d.shape}")
                else:
                    print(f"    Found GT boxes: type={type(gt_boxes_3d)}")
            else:
                print(f"    No GT boxes found")
        
        # Get lidar2img
        lidar2img = None
        if 'img_metas' in data:
            img_metas = data['img_metas']
            if hasattr(img_metas, 'data'):
                img_metas = img_metas.data
            elif hasattr(img_metas, '_data'):
                img_metas = img_metas._data
            
            if isinstance(img_metas, list):
                img_metas = img_metas[0]
                if hasattr(img_metas, 'data'):
                    img_metas = img_metas.data
                elif hasattr(img_metas, '_data'):
                    img_metas = img_metas._data
                
                if isinstance(img_metas, list) and len(img_metas) > 0:
                    img_metas = img_metas[0]
                    if hasattr(img_metas, 'data'):
                        img_metas = img_metas.data
            
            if isinstance(img_metas, dict):
                lidar2img_list = img_metas.get('lidar2img', None)
                if lidar2img_list is not None:
                    if hasattr(lidar2img_list, 'data'):
                        lidar2img_list = lidar2img_list.data
                    if isinstance(lidar2img_list, list) and len(lidar2img_list) > 0:
                        lidar2img = lidar2img_list[0]
                        if isinstance(lidar2img, list) and len(lidar2img) > 0:
                            lidar2img = lidar2img[0]
                        if isinstance(lidar2img, torch.Tensor):
                            lidar2img = lidar2img.cpu().numpy()
        
        # Draw ground truth boxes
        vis_img = img.copy()
        num_gt = 0
        if gt_boxes_3d is not None and lidar2img is not None:
            if isinstance(gt_boxes_3d, torch.Tensor):
                gt_boxes_3d_np = gt_boxes_3d.cpu().numpy()
                if gt_boxes_3d_np.ndim == 1:
                    gt_boxes_3d_np = gt_boxes_3d_np.reshape(1, -1)
                
                num_gt = len(gt_boxes_3d_np)
                for box_tensor in gt_boxes_3d_np:
                    if box_tensor.ndim == 1:
                        box_tensor = box_tensor.reshape(1, -1)
                    box_tensor_torch = torch.from_numpy(box_tensor)
                    vis_img = draw_3d_box_on_image(vis_img, box_tensor_torch, lidar2img, 
                                                   color=(0, 255, 0), thickness=3)  # Green for GT
        
        # Add text
        cv2.putText(vis_img, f"Sample {idx+1}: {num_gt} GT boxes", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Save image
        output_path = osp.join(out_dir, f'gt_sample_{idx:04d}.jpg')
        cv2.imwrite(output_path, vis_img)
        print(f"  Sample {idx+1}: Saved {num_gt} GT boxes to {output_path}")
    
    print(f"\nVisualization complete! Results saved to {out_dir}")

def parse_args():
    parser = argparse.ArgumentParser(description='Visualize ground truth annotations')
    parser.add_argument('config', help='test config file path')
    parser.add_argument(
        '--data-root',
        type=str,
        default='/workspace/data',
        help='data root path')
    parser.add_argument(
        '--ann-file',
        type=str,
        default='/workspace/data/ada_track_infos_val.pkl',
        help='annotation file path')
    parser.add_argument(
        '--out-dir',
        type=str,
        default='work_dirs/gt_visualization',
        help='output directory')
    parser.add_argument(
        '--num-samples',
        type=int,
        default=10,
        help='number of samples to visualize')
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Load config
    cfg = Config.fromfile(args.config)
    
    # Import plugin if needed
    if hasattr(cfg, 'plugin') and cfg.plugin:
        if hasattr(cfg, 'plugin_dir'):
            import sys
            plugin_dir = cfg.plugin_dir
            if plugin_dir not in sys.path:
                sys.path.insert(0, plugin_dir)
        try:
            import plugin.track
            from plugin.track.datasets.nusc_track_dataset import NuScenesTrackDataset
            print("Plugin loaded successfully")
        except ImportError as e:
            print(f"Warning: Could not import plugin: {e}")
    
    # Check if dataset is registered
    from mmdet.datasets import DATASETS
    if 'NuScenesTrackDataset' not in DATASETS:
        print("Warning: NuScenesTrackDataset is NOT in DATASETS registry, trying to import...")
        try:
            import plugin.track
            from plugin.track.datasets.nusc_track_dataset import NuScenesTrackDataset
            print("NuScenesTrackDataset is now registered in DATASETS registry")
        except ImportError as e:
            print(f"Error: Could not import NuScenesTrackDataset: {e}")
            return
    
    # Update data paths - keep test_mode=True but we'll load GT manually
    if hasattr(cfg.data, 'val'):
        cfg.data.val.data_root = args.data_root
        cfg.data.val.ann_file = args.ann_file
        # Keep test_mode=True to use test pipeline, but we'll load GT from raw data
    elif hasattr(cfg.data, 'test'):
        cfg.data.test.data_root = args.data_root
        cfg.data.test.ann_file = args.ann_file
        # Keep test_mode=True to use test pipeline, but we'll load GT from raw data
    
    # Build dataset
    if hasattr(cfg.data, 'val'):
        dataset = build_dataset(cfg.data.val)
    else:
        dataset = build_dataset(cfg.data.test)
    
    # Visualize
    visualize_annotations(dataset, args.out_dir, args.num_samples)

if __name__ == '__main__':
    main()

