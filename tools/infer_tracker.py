# ------------------------------------------------------------------------
# ADA-Track
# Copyright (c) 2024 Shuxiao Ding. All Rights Reserved.
# ------------------------------------------------------------------------
# Simple inference script for visualizing detection results on validation set

import argparse
import os
import torch
import numpy as np
import cv2
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet.apis import set_random_seed
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmcv.parallel import MMDataParallel
import mmcv
from os import path as osp
from mmdet3d.core.bbox import LiDARInstance3DBoxes

def parse_args():
    parser = argparse.ArgumentParser(description='Inference tracker on validation set')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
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
        default='work_dirs/inference_results',
        help='output directory for visualization')
    parser.add_argument(
        '--num-samples',
        type=int,
        default=None,
        help='number of samples to visualize (None means all samples)')
    parser.add_argument(
        '--score-thr',
        type=float,
        default=0.3,
        help='score threshold for visualization')
    parser.add_argument(
        '--device',
        default='cuda:0',
        help='device used for inference')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    return parser.parse_args()


def draw_3d_box_on_image(img, box_3d, lidar2img, color=(0, 255, 0), thickness=2, debug=False):
    """Draw 3D bounding box on image by projecting to 2D.
    
    Args:
        img: numpy array, shape (H, W, 3)
        box_3d: BaseInstance3DBoxes or tensor
        lidar2img: 4x4 transformation matrix from lidar to image
        color: BGR color tuple
        thickness: line thickness
        debug: whether to print debug information
    """
    try:
        if lidar2img is None:
            if debug:
                print("    Warning: lidar2img is None, cannot draw box")
            return img
        
        # Convert to LiDARInstance3DBoxes if needed
        if isinstance(box_3d, torch.Tensor):
            # Check box dimension - if 9, use box_dim=9; if 7, use box_dim=7
            box_dim = box_3d.shape[-1]
            if box_dim == 9:
                # 9D: (x, y, z, w, l, h, yaw, vx, vy) - use box_dim=9
                boxes = LiDARInstance3DBoxes(box_3d, box_dim=9)
            elif box_dim == 7:
                # 7D: (x, y, z, w, l, h, yaw) - use default box_dim=7
                boxes = LiDARInstance3DBoxes(box_3d, box_dim=7)
            else:
                if debug:
                    print(f"    Warning: Unsupported box_dim={box_dim}, expected 7 or 9")
                return img
        elif hasattr(box_3d, 'tensor'):
            boxes = box_3d
        else:
            if debug:
                print(f"    Warning: box_3d type {type(box_3d)} not supported")
            return img
        
        # Get 3D box corners: (N, 8, 3) -> (8, 3) for single box
        corners_3d = boxes.corners.numpy() if isinstance(boxes.corners, torch.Tensor) else boxes.corners
        # corners_3d shape is (N, 8, 3), we need (8, 3) for a single box
        if corners_3d.ndim == 3:
            corners_3d = corners_3d[0]  # Take first box: (8, 3)
        if debug:
            print(f"    corners_3d shape: {corners_3d.shape}, range: [{corners_3d.min():.2f}, {corners_3d.max():.2f}]")
        
        # Project 3D corners to 2D
        corners_3d_homo = np.concatenate([corners_3d, np.ones((corners_3d.shape[0], 1))], axis=1)  # (8, 4)
        corners_2d_homo = (lidar2img @ corners_3d_homo.T).T  # (8, 4)
        corners_2d = corners_2d_homo[:, :2] / (corners_2d_homo[:, 2:3] + 1e-8)  # (8, 2)
        
        # Filter points behind camera
        valid = corners_2d_homo[:, 2] > 0
        if not valid.any():
            if debug:
                print(f"    Warning: All points behind camera (z <= 0)")
            return img
        
        corners_2d = corners_2d[valid].astype(int)
        
        # Clip to image bounds
        H, W = img.shape[:2]
        corners_2d[:, 0] = np.clip(corners_2d[:, 0], 0, W - 1)
        corners_2d[:, 1] = np.clip(corners_2d[:, 1], 0, H - 1)
        
        if debug:
            print(f"    corners_2d shape: {corners_2d.shape}, x range: [{corners_2d[:, 0].min()}, {corners_2d[:, 0].max()}], y range: [{corners_2d[:, 1].min()}, {corners_2d[:, 1].max()}]")
            print(f"    Image size: {W}x{H}")
        
        # Draw box edges
        # Define edges: front face (0,1,2,3) and back face (4,5,6,7)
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
        else:
            if debug:
                print(f"    Warning: Only {len(corners_2d)} valid corners, need at least 4")
    except Exception as e:
        if debug:
            print(f"    Error drawing 3D box: {e}")
            import traceback
            traceback.print_exc()
    
    return img


def visualize_results(model, dataloader, out_dir, num_samples=None, score_thr=0.3):
    """Run inference and visualize results on validation set."""
    os.makedirs(out_dir, exist_ok=True)
    
    model.eval()
    sample_count = 0
    detection_count = 0  # 统计检测到目标的样本数
    
    # 确定要处理的样本数
    if num_samples is None:
        total_samples = len(dataloader.dataset) if hasattr(dataloader, 'dataset') else None
        num_samples = total_samples if total_samples is not None else 1000
        print(f"Processing all {num_samples} samples in the dataset...")
    else:
        print(f"Processing {num_samples} samples...")
    
    print(f"Running inference on validation set...")
    
    for i, data in enumerate(dataloader):
        if sample_count >= num_samples:
            break
        
        # 每100个batch输出一次进度
        if (i + 1) % 100 == 0 or i == 0:
            print(f"\nProcessing batch {i+1}...")
        
        # Run inference
        with torch.no_grad():
            try:
                results = model(return_loss=False, rescale=True, **data)
                # Debug: print result type and content
                if results is None:
                    print(f"  Warning: Model returned None for batch {i+1}")
                elif isinstance(results, list):
                    print(f"  Debug: Results is a list with {len(results)} items")
                    if len(results) > 0:
                        print(f"  Debug: First result type: {type(results[0])}")
                        if results[0] is not None:
                            print(f"  Debug: First result keys: {list(results[0].keys()) if isinstance(results[0], dict) else 'Not a dict'}")
                else:
                    print(f"  Debug: Results type: {type(results)}")
                    if results is not None:
                        print(f"  Debug: Result keys: {list(results.keys()) if isinstance(results, dict) else 'Not a dict'}")
            except Exception as e:
                print(f"  Error during inference: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # Check if results is None
        if results is None:
            print(f"  Warning: Inference returned None for batch {i+1}")
            continue
        
        # Process results for each sample in batch
        # Results should be a list: [result_dict] or [None]
        if not isinstance(results, list):
            print(f"  Warning: Results is not a list, type: {type(results)}")
            continue
        
        batch_size = len(results)
        
        for batch_idx in range(batch_size):
            if sample_count >= num_samples:
                break
            
            result = results[batch_idx]
            
            # Check if result is None (no detections)
            if result is None:
                if (sample_count + 1) % 100 == 0 or (sample_count + 1) <= 10:
                    print(f"  Sample {sample_count+1}/{num_samples}: No detections (result is None)")
                
                # Still try to save an image without boxes
                # Get images for visualization even if no detections
                img_saved = False
                if 'img' in data:
                    imgs = data['img']
                    
                    # Handle DataContainer (MMCV's data container)
                    if hasattr(imgs, 'data'):
                        imgs = imgs.data
                    elif hasattr(imgs, '_data'):
                        imgs = imgs._data
                    
                    if isinstance(imgs, list):
                        imgs = imgs[0]
                        # Handle nested DataContainer
                        if hasattr(imgs, 'data'):
                            imgs = imgs.data
                        elif hasattr(imgs, '_data'):
                            imgs = imgs._data
                    
                    if isinstance(imgs, torch.Tensor):
                        if imgs.dim() == 6:
                            img_tensor = imgs[batch_idx, 0, 0]
                        elif imgs.dim() == 5:
                            img_tensor = imgs[batch_idx, 0]
                        elif imgs.dim() == 4:
                            img_tensor = imgs[batch_idx]
                        else:
                            # Skip this sample if tensor shape is unexpected
                            sample_count += 1
                            continue
                        
                        img = img_tensor.cpu().numpy().transpose(1, 2, 0)
                        mean = np.array([103.530, 116.280, 123.675])
                        std = np.array([1.0, 1.0, 1.0])
                        img = img * std + mean
                        img = np.clip(img, 0, 255).astype(np.uint8)
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                        
                        # Save image without boxes
                        output_path = osp.join(out_dir, f'sample_{sample_count:04d}_no_detections.jpg')
                        success = cv2.imwrite(output_path, img)
                        if success:
                            img_saved = True
                            if (sample_count + 1) <= 10 or (sample_count + 1) % 100 == 0:
                                print(f"  Saved image without detections to {output_path}")
                
                sample_count += 1
                continue
            
            # Get images
            if 'img' in data:
                imgs = data['img']
                
                # Handle DataContainer (MMCV's data container)
                if hasattr(imgs, 'data'):
                    imgs = imgs.data
                elif hasattr(imgs, '_data'):
                    imgs = imgs._data
                
                if isinstance(imgs, list):
                    imgs = imgs[0]  # Take first item
                    # Handle nested DataContainer
                    if hasattr(imgs, 'data'):
                        imgs = imgs.data
                    elif hasattr(imgs, '_data'):
                        imgs = imgs._data
                
                # Handle different tensor shapes
                if isinstance(imgs, torch.Tensor):
                    if imgs.dim() == 6:  # (B, T, num_cam, C, H, W)
                        img_tensor = imgs[batch_idx, 0, 0]  # Take first frame, first camera
                    elif imgs.dim() == 5:  # (B, num_cam, C, H, W)
                        img_tensor = imgs[batch_idx, 0]
                    elif imgs.dim() == 4:  # (B, C, H, W)
                        img_tensor = imgs[batch_idx]
                    else:
                        print(f"Warning: Unexpected image shape: {imgs.shape}")
                        continue
                    
                    # Convert to numpy
                    img = img_tensor.cpu().numpy().transpose(1, 2, 0)  # (H, W, C)
                    
                    # Denormalize (assuming ImageNet normalization)
                    mean = np.array([103.530, 116.280, 123.675])
                    std = np.array([1.0, 1.0, 1.0])
                    img = img * std + mean
                    img = np.clip(img, 0, 255).astype(np.uint8)
                    # Convert RGB to BGR for OpenCV
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                else:
                    img = imgs[batch_idx] if isinstance(imgs, list) else imgs
            else:
                print("Warning: No images found in data")
                continue
            
            # Extract detection results
            if result is None:
                # 每100个样本或前10个样本输出详细信息
                if (sample_count + 1) <= 10 or (sample_count + 1) % 100 == 0:
                    print(f"  Sample {sample_count+1}/{num_samples}: No detections (result is None)")
                sample_count += 1
                continue
            
            if 'pts_bbox' in result:
                boxes_3d = result['pts_bbox'].get('boxes_3d', None)
                scores_3d = result['pts_bbox'].get('scores_3d', None)
                labels_3d = result['pts_bbox'].get('labels_3d', None)
            else:
                boxes_3d = result.get('boxes_3d', None)
                scores_3d = result.get('scores_3d', None)
                labels_3d = result.get('labels_3d', None)
            
            if boxes_3d is None:
                print(f"  Sample {sample_count+1}: No detections")
                sample_count += 1
                continue
            
            # Convert to tensor if needed
            if isinstance(boxes_3d, list):
                if len(boxes_3d) == 0:
                    print(f"  Sample {sample_count+1}: No detections")
                    sample_count += 1
                    continue
                boxes_3d = boxes_3d[0].tensor if hasattr(boxes_3d[0], 'tensor') else torch.stack(boxes_3d)
            
            if isinstance(scores_3d, list):
                scores_3d = torch.stack(scores_3d) if len(scores_3d) > 0 else torch.tensor([])
            
            # Filter by score threshold
            if scores_3d is not None:
                if isinstance(scores_3d, torch.Tensor):
                    valid = scores_3d > score_thr
                    boxes_3d = boxes_3d[valid]
                    scores_3d = scores_3d[valid]
                else:
                    valid = np.array(scores_3d) > score_thr
                    boxes_3d = boxes_3d[valid]
                    scores_3d = np.array(scores_3d)[valid]
            
            num_detections = len(boxes_3d) if hasattr(boxes_3d, '__len__') else 0
            
            # 统计检测结果
            if num_detections > 0:
                detection_count += 1
                # 每100个样本或前10个样本输出详细信息
                if (sample_count + 1) <= 10 or (sample_count + 1) % 100 == 0:
                    print(f"  Sample {sample_count+1}/{num_samples}: Found {num_detections} detections")
            
            # Get lidar2img transformation
            lidar2img = None
            if 'img_metas' in data:
                img_metas = data['img_metas']
                
                # Handle DataContainer
                if hasattr(img_metas, 'data'):
                    img_metas = img_metas.data
                elif hasattr(img_metas, '_data'):
                    img_metas = img_metas._data
                
                # Debug: print img_metas structure before processing
                if (sample_count + 1) <= 5:
                    print(f"  Debug sample {sample_count+1}: img_metas type: {type(img_metas)}")
                    if isinstance(img_metas, list):
                        print(f"  img_metas length: {len(img_metas)}")
                        if len(img_metas) > 0:
                            print(f"  img_metas[0] type: {type(img_metas[0])}")
                            if isinstance(img_metas[0], dict):
                                print(f"  img_metas[0] keys: {list(img_metas[0].keys())}")
                
                if isinstance(img_metas, list):
                    # Get the correct batch element
                    img_metas_item = img_metas[batch_idx] if batch_idx < len(img_metas) else img_metas[0]
                    
                    # Handle nested DataContainer
                    if hasattr(img_metas_item, 'data'):
                        img_metas_item = img_metas_item.data
                    elif hasattr(img_metas_item, '_data'):
                        img_metas_item = img_metas_item._data
                    
                    # Handle nested list (img_metas[0] might also be a list)
                    if isinstance(img_metas_item, list):
                        if len(img_metas_item) > 0:
                            img_metas_item = img_metas_item[0]  # Take first element
                            # Handle DataContainer again
                            if hasattr(img_metas_item, 'data'):
                                img_metas_item = img_metas_item.data
                            elif hasattr(img_metas_item, '_data'):
                                img_metas_item = img_metas_item._data
                    
                    # Debug: check what we have now
                    if (sample_count + 1) <= 5:
                        print(f"  After extraction, img_metas_item type: {type(img_metas_item)}")
                        if isinstance(img_metas_item, dict):
                            print(f"  img_metas_item keys: {list(img_metas_item.keys())}")
                    
                    # Now img_metas_item should be a dict
                    if isinstance(img_metas_item, dict):
                        lidar2img_list = img_metas_item.get('lidar2img', None)
                        if lidar2img_list is not None:
                            # Handle DataContainer for lidar2img
                            if hasattr(lidar2img_list, 'data'):
                                lidar2img_list = lidar2img_list.data
                            elif hasattr(lidar2img_list, '_data'):
                                lidar2img_list = lidar2img_list._data
                            
                            if isinstance(lidar2img_list, list) and len(lidar2img_list) > 0:
                                lidar2img = lidar2img_list[0]  # Take first camera
                                # Handle nested list (lidar2img might be a list containing array)
                                if isinstance(lidar2img, list) and len(lidar2img) > 0:
                                    lidar2img = lidar2img[0]
                                if isinstance(lidar2img, torch.Tensor):
                                    lidar2img = lidar2img.cpu().numpy()
                                elif isinstance(lidar2img, np.ndarray):
                                    lidar2img = lidar2img  # Already numpy array
                            elif isinstance(lidar2img_list, torch.Tensor):
                                # If it's a tensor directly, might be shape [num_cam, 4, 4]
                                if lidar2img_list.dim() == 3:
                                    lidar2img = lidar2img_list[0].cpu().numpy()
                                else:
                                    lidar2img = lidar2img_list.cpu().numpy()
                            elif isinstance(lidar2img_list, np.ndarray):
                                # If it's a numpy array directly
                                if lidar2img_list.ndim == 3:
                                    lidar2img = lidar2img_list[0]
                                else:
                                    lidar2img = lidar2img_list
                elif isinstance(img_metas, dict):
                    # Direct dict access (shouldn't happen but handle it)
                    lidar2img_list = img_metas.get('lidar2img', None)
                    if lidar2img_list is not None:
                        if isinstance(lidar2img_list, list) and len(lidar2img_list) > 0:
                            lidar2img = lidar2img_list[0]
                            if isinstance(lidar2img, torch.Tensor):
                                lidar2img = lidar2img.cpu().numpy()
            
            # Debug: check lidar2img
            if (sample_count + 1) <= 5:
                if lidar2img is None:
                    print(f"  Warning: lidar2img is None for sample {sample_count+1}")
                else:
                    print(f"  lidar2img shape: {lidar2img.shape if hasattr(lidar2img, 'shape') else 'no shape'}")
                    print(f"  lidar2img:\n{lidar2img}")
            
            # Draw boxes on image
            vis_img = img.copy()
            if lidar2img is not None and num_detections > 0:
                debug_draw = (sample_count + 1) <= 5  # Debug first 5 samples
                if debug_draw:
                    print(f"  Drawing {num_detections} 3D boxes on image...")
                if isinstance(boxes_3d, torch.Tensor):
                    boxes_3d_np = boxes_3d.cpu().numpy()
                    # Ensure boxes_3d_np is 2D: [N, 9]
                    if boxes_3d_np.ndim == 1:
                        boxes_3d_np = boxes_3d_np.reshape(1, -1)
                    for idx, box_tensor in enumerate(boxes_3d_np):
                        # Convert to LiDARInstance3DBoxes format - ensure it's [1, 9]
                        if box_tensor.ndim == 1:
                            box_tensor = box_tensor.reshape(1, -1)
                        box_tensor_torch = torch.from_numpy(box_tensor)
                        vis_img = draw_3d_box_on_image(vis_img, box_tensor_torch, lidar2img, 
                                                       color=(0, 255, 0), thickness=3, 
                                                       debug=debug_draw and idx < 2)  # Debug first 2 boxes
                        if debug_draw and idx < 3:  # Print first 3 boxes
                            print(f"    Box {idx}: shape={box_tensor.shape}, first few values={box_tensor[:5]}")
                else:
                    for idx, box in enumerate(boxes_3d):
                        # Handle different box formats
                        if isinstance(box, torch.Tensor):
                            box_np = box.cpu().numpy()
                            if box_np.ndim == 1:
                                box_np = box_np.reshape(1, -1)
                            box_tensor_torch = torch.from_numpy(box_np)
                        elif hasattr(box, 'tensor'):
                            box_tensor_torch = box.tensor
                            if box_tensor_torch.dim() == 1:
                                box_tensor_torch = box_tensor_torch.unsqueeze(0)
                        else:
                            continue
                        vis_img = draw_3d_box_on_image(vis_img, box_tensor_torch, lidar2img, 
                                                      color=(0, 255, 0), thickness=3,
                                                      debug=debug_draw and idx < 2)
                        if debug_draw and idx < 3:
                            print(f"    Box {idx}: type={type(box)}")
            elif num_detections > 0:
                print(f"  Warning: Cannot draw boxes - lidar2img is None but {num_detections} detections found")
            
            # Save visualization
            output_path = osp.join(out_dir, f'sample_{sample_count:04d}.jpg')
            cv2.imwrite(output_path, vis_img)
            print(f"  Saved visualization to {output_path}")
            
            sample_count += 1
    
    print(f"\n{'='*60}")
    print(f"Inference complete!")
    print(f"  Total samples processed: {sample_count}")
    print(f"  Samples with detections: {detection_count}")
    print(f"  Samples without detections: {sample_count - detection_count}")
    print(f"  Detection rate: {detection_count/sample_count*100:.2f}%" if sample_count > 0 else "  Detection rate: 0%")
    print(f"  Results saved to {out_dir}")
    print(f"{'='*60}")


def main():
    args = parse_args()
    
    # Set random seed
    set_random_seed(args.seed, deterministic=False)
    
    # Load config using Config.fromfile (this handles _base_ inheritance)
    # Use absolute path to ensure correct loading
    config_path = os.path.abspath(args.config)
    print(f"Loading config from: {config_path}")
    
    # Pre-load data and model from file (similar to test.py)
    data_from_file = None
    model_from_file = None
    try:
        import importlib.util
        import sys
        # Add workspace to path
        workspace_dir = os.getcwd()
        if workspace_dir not in sys.path:
            sys.path.insert(0, workspace_dir)
        
        spec = importlib.util.spec_from_file_location("config_temp", config_path)
        temp_module = importlib.util.module_from_spec(spec)
        import builtins
        temp_module.__builtins__ = builtins
        spec.loader.exec_module(temp_module)
        
        if hasattr(temp_module, 'data'):
            data_from_file = temp_module.data
            print("Pre-loaded data config from file")
        if hasattr(temp_module, 'model'):
            model_from_file = temp_module.model
            print("Pre-loaded model config from file")
    except Exception as e:
        print(f"Warning: Could not pre-load config: {e}")
    
    # Load config with Config.fromfile
    try:
        cfg = Config.fromfile(config_path)
        print("Config loaded with Config.fromfile")
    except Exception as e:
        print(f"Error loading config with Config.fromfile: {e}")
        import traceback
        traceback.print_exc()
        # Create empty config as fallback
        cfg = Config(dict())
    
    # Restore pre-loaded values if Config.fromfile didn't load them
    if data_from_file is not None and 'data' not in cfg:
        cfg.data = data_from_file
        print("Restored pre-loaded data config to cfg")
    
    if model_from_file is not None and 'model' not in cfg:
        cfg.model = model_from_file
        print("Restored pre-loaded model config to cfg")
    
    # Always try to load data and model directly from file as backup
    # This is necessary because Config.fromfile may not always work correctly with _base_ inheritance
    print("Attempting to load data and model directly from config file...")
    data_loaded = False
    model_loaded = False
    
    try:
        import importlib.util
        import sys
        config_path = os.path.abspath(args.config)
        print(f"Config file path: {config_path}")
        print(f"Config file exists: {os.path.exists(config_path)}")
        
        # Add workspace to path for imports
        workspace_dir = os.getcwd()  # Use current working directory
        if workspace_dir not in sys.path:
            sys.path.insert(0, workspace_dir)
            print(f"Added workspace to path: {workspace_dir}")
        
        # Add config directory to path
        config_dir = os.path.dirname(config_path)
        if config_dir not in sys.path:
            sys.path.insert(0, config_dir)
            print(f"Added config dir to path: {config_dir}")
        
        # Use importlib to load the config as a module (handles _base_ better)
        spec = importlib.util.spec_from_file_location("config_module", config_path)
        if spec is None:
            raise ValueError(f"Could not create spec from {config_path}")
        
        config_module = importlib.util.module_from_spec(spec)
        
        # Set up the module's namespace with necessary built-ins
        import builtins
        config_module.__builtins__ = builtins
        config_module.__file__ = config_path
        
        # Execute the module
        print("Executing config file as module...")
        spec.loader.exec_module(config_module)
        print("Config file executed successfully")
        
        # Extract data and model from executed module
        if hasattr(config_module, 'data'):
            if 'data' not in cfg:
                cfg.data = config_module.data
                print("Successfully loaded data config from file")
                data_loaded = True
            else:
                print("Data config already in cfg")
                data_loaded = True
        else:
            print("Warning: 'data' not found in executed config module")
            print(f"Available attributes in config module: {[attr for attr in dir(config_module) if not attr.startswith('_')]}")
        
        if hasattr(config_module, 'model'):
            if 'model' not in cfg:
                cfg.model = config_module.model
                print("Successfully loaded model config from file")
                model_loaded = True
            else:
                print("Model config already in cfg")
                model_loaded = True
        else:
            print("Warning: 'model' not found in executed config module")
                
    except Exception as e:
        print(f"Error loading config directly from file: {e}")
        import traceback
        traceback.print_exc()
        print("\nTrying alternative method: reading and executing config file directly...")
        
        # Alternative: read and exec
        try:
            config_path = os.path.abspath(args.config)
            with open(config_path, 'r', encoding='utf-8') as f:
                config_code = f.read()
            
            # Create a namespace
            config_namespace = {
                '__builtins__': __builtins__,
                '__file__': config_path,
                '__name__': '__config__',
            }
            
            # Execute
            exec(compile(config_code, config_path, 'exec'), config_namespace)
            
            if 'data' in config_namespace and not data_loaded:
                cfg.data = config_namespace['data']
                print("Successfully loaded data config using exec method")
                data_loaded = True
            
            if 'model' in config_namespace and not model_loaded:
                cfg.model = config_namespace['model']
                print("Successfully loaded model config using exec method")
                model_loaded = True
        except Exception as e2:
            print(f"Alternative method also failed: {e2}")
    
    # Debug: print config keys
    print(f"Debug: 'data' in cfg: {'data' in cfg}")
    print(f"Debug: 'model' in cfg: {'model' in cfg}")
    if hasattr(cfg, '_cfg_dict'):
        keys = list(cfg._cfg_dict.keys())
        print(f"Debug: _cfg_dict has {len(keys)} keys")
        if len(keys) > 0:
            print(f"Debug: _cfg_dict keys (first 20): {keys[:20]}")
    
    # Import plugin if needed
    if hasattr(cfg, 'plugin') and cfg.plugin:
        import importlib
        if hasattr(cfg, 'plugin_dir'):
            plugin_dir = cfg.plugin_dir
            _module_path = plugin_dir.rstrip('/').replace('/', '.')
            importlib.import_module(_module_path)
        else:
            import plugin.track
    
    # Verify dataset registration
    from mmdet.datasets import DATASETS
    if 'NuScenesTrackDataset' not in DATASETS:
        print("Warning: NuScenesTrackDataset not in registry, importing...")
        import plugin.track
    
    # Update data config - use same approach as test.py
    # First check if data exists in cfg
    if 'data' not in cfg:
        # Try to access via _cfg_dict
        if hasattr(cfg, '_cfg_dict') and 'data' in cfg._cfg_dict:
            data_cfg = cfg._cfg_dict['data']
        else:
            raise ValueError("No 'data' config found in config file. Please check your config file.")
    else:
        data_cfg = cfg.data
    
    # Now get test or val config
    test_cfg = None
    if isinstance(data_cfg, dict):
        if 'test' in data_cfg:
            test_cfg = data_cfg['test']
        elif 'val' in data_cfg:
            test_cfg = data_cfg['val']
    else:
        # ConfigDict object
        if 'test' in data_cfg:
            test_cfg = data_cfg.test
        elif 'val' in data_cfg:
            test_cfg = data_cfg.val
        elif hasattr(data_cfg, 'test'):
            test_cfg = data_cfg.test
        elif hasattr(data_cfg, 'val'):
            test_cfg = data_cfg.val
    
    if test_cfg is None:
        raise ValueError("No test or val data config found in config file. Available keys: " + 
                        (str(list(data_cfg.keys())) if isinstance(data_cfg, dict) else 
                         str([k for k in dir(data_cfg) if not k.startswith('_')])))
    
    # Update test config
    if isinstance(test_cfg, dict):
        test_cfg['data_root'] = args.data_root
        test_cfg['ann_file'] = args.ann_file
        test_cfg['test_mode'] = True
        if 'type' not in test_cfg:
            test_cfg['type'] = 'NuScenesTrackDataset'
    else:
        test_cfg.data_root = args.data_root
        test_cfg.ann_file = args.ann_file
        test_cfg.test_mode = True
        if not hasattr(test_cfg, 'type') or 'type' not in test_cfg:
            test_cfg.type = 'NuScenesTrackDataset'
    
    # Build dataset
    dataset = build_dataset(test_cfg)
    
    # Build dataloader
    # Get workers_per_gpu safely (same as test.py)
    if 'data' in cfg:
        workers_per_gpu = cfg.data.get('workers_per_gpu', 4) if hasattr(cfg.data, 'get') else getattr(cfg.data, 'workers_per_gpu', 4)
    else:
        workers_per_gpu = 4
    
    dataloader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=workers_per_gpu,
        dist=False,
        shuffle=False
    )
    
    # Build model
    if 'model' not in cfg:
        raise AttributeError('Config must have a "model" attribute')
    
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    
    # Load checkpoint with strict=False to ignore mismatched layers
    # This is necessary because training config might differ from inference config
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu', strict=False)
    
    # Temporarily lower filter_score_thresh and score_thresh to see raw detections
    # This helps debug why no detections are found
    # From debug output: max score is only 0.2161, but score_thresh=0.4, so no tracks are initialized
    if hasattr(model, 'track_base'):
        original_filter_thresh = model.track_base.filter_score_thresh
        original_score_thresh = model.track_base.score_thresh
        model.track_base.filter_score_thresh = 0.01  # Very low threshold for debugging
        model.track_base.score_thresh = 0.15  # Lower from 0.4 to 0.15 to allow tracks to be initialized
        print(f"Temporarily lowered filter_score_thresh from {original_filter_thresh} to 0.01 for debugging")
        print(f"Temporarily lowered score_thresh from {original_score_thresh} to 0.15 for debugging")
    
    # Move model to device
    model = MMDataParallel(model, device_ids=[0])
    model.eval()
    
    # Also modify thresholds after wrapping with MMDataParallel
    if hasattr(model, 'module') and hasattr(model.module, 'track_base'):
        model.module.track_base.filter_score_thresh = 0.01
        model.module.track_base.score_thresh = 0.15
        print("Set filter_score_thresh to 0.01 and score_thresh to 0.15 after MMDataParallel wrapping")
    
    print(f"Model loaded from {args.checkpoint}")
    print(f"Dataset size: {len(dataset)}")
    
    # Run inference and visualize
    visualize_results(
        model,
        dataloader,
        args.out_dir,
        num_samples=args.num_samples,
        score_thr=args.score_thr
    )


if __name__ == '__main__':
    main()

