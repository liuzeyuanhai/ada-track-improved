# ------------------------------------------------------------------------
# ADA-Track
# Compare ground truth and predictions side by side
# ------------------------------------------------------------------------

import argparse
import os
import sys
import torch
import numpy as np
import cv2
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmcv.parallel import MMDataParallel
from mmdet3d.core.bbox import LiDARInstance3DBoxes
import mmcv
from os import path as osp

# Import plugin
try:
    import plugin.track
    from plugin.track.datasets.nusc_track_dataset import NuScenesTrackDataset
except ImportError:
    workspace_dir = os.getcwd()
    if workspace_dir not in sys.path:
        sys.path.insert(0, workspace_dir)
    import plugin.track
    from plugin.track.datasets.nusc_track_dataset import NuScenesTrackDataset

def draw_3d_box_on_image(img, box_3d, lidar2img, color=(0, 255, 0), thickness=2, debug=False):
    """Draw 3D bounding box on image."""
    try:
        if lidar2img is None:
            if debug:
                print(f"      Warning: lidar2img is None")
            return img
        
        if isinstance(box_3d, torch.Tensor):
            box_dim = box_3d.shape[-1]
            if box_dim == 9:
                boxes = LiDARInstance3DBoxes(box_3d, box_dim=9)
            elif box_dim == 7:
                boxes = LiDARInstance3DBoxes(box_3d, box_dim=7)
            else:
                if debug:
                    print(f"      Warning: box_dim={box_dim} not supported")
                return img
        elif hasattr(box_3d, 'tensor'):
            boxes = box_3d
        else:
            if debug:
                print(f"      Warning: box_3d type {type(box_3d)} not supported")
            return img
        
        corners_3d = boxes.corners.numpy() if isinstance(boxes.corners, torch.Tensor) else boxes.corners
        if corners_3d.ndim == 3:
            corners_3d = corners_3d[0]
        
        if debug:
            print(f"      corners_3d shape: {corners_3d.shape}, range: [{corners_3d.min():.2f}, {corners_3d.max():.2f}]")
        
        corners_3d_homo = np.concatenate([corners_3d, np.ones((corners_3d.shape[0], 1))], axis=1)
        corners_2d_homo = (lidar2img @ corners_3d_homo.T).T
        corners_2d = corners_2d_homo[:, :2] / (corners_2d_homo[:, 2:3] + 1e-8)
        
        valid = corners_2d_homo[:, 2] > 0
        if not valid.any():
            if debug:
                print(f"      Warning: All {len(corners_2d_homo)} points behind camera (z <= 0)")
            return img
        
        if debug:
            print(f"      Valid points: {valid.sum()}/{len(valid)}")
        
        corners_2d = corners_2d[valid].astype(int)
        H, W = img.shape[:2]
        
        # Check if points are within image bounds before clipping
        x_min, x_max = corners_2d[:, 0].min(), corners_2d[:, 0].max()
        y_min, y_max = corners_2d[:, 1].min(), corners_2d[:, 1].max()
        
        if debug:
            print(f"      Before clipping: x=[{x_min}, {x_max}], y=[{y_min}, {y_max}], image size: {W}x{H}")
        
        # Check if box is completely outside image
        if x_max < 0 or x_min >= W or y_max < 0 or y_min >= H:
            if debug:
                print(f"      Warning: Box completely outside image bounds")
            # Draw center point and direction indicator
            center_2d = corners_2d.mean(axis=0).astype(int)
            
            # Draw a large circle at the edge of the image to indicate direction
            if x_min >= W:  # Box is to the right
                edge_x = W - 1
                edge_y = np.clip(center_2d[1], 0, H - 1)
                cv2.circle(img, (edge_x, edge_y), 20, color, -1)
                cv2.putText(img, "->", (edge_x - 30, edge_y + 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            elif x_max < 0:  # Box is to the left
                edge_x = 0
                edge_y = np.clip(center_2d[1], 0, H - 1)
                cv2.circle(img, (edge_x, edge_y), 20, color, -1)
                cv2.putText(img, "<-", (edge_x + 5, edge_y + 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            elif y_min >= H:  # Box is below
                edge_x = np.clip(center_2d[0], 0, W - 1)
                edge_y = H - 1
                cv2.circle(img, (edge_x, edge_y), 20, color, -1)
            elif y_max < 0:  # Box is above
                edge_x = np.clip(center_2d[0], 0, W - 1)
                edge_y = 0
                cv2.circle(img, (edge_x, edge_y), 20, color, -1)
            else:
                # Fallback: draw at clipped center
                center_2d[0] = np.clip(center_2d[0], 0, W - 1)
                center_2d[1] = np.clip(center_2d[1], 0, H - 1)
                cv2.circle(img, tuple(center_2d), 20, color, -1)
            return img
        
        # Clip points to image bounds
        corners_2d_clipped = corners_2d.copy()
        corners_2d_clipped[:, 0] = np.clip(corners_2d_clipped[:, 0], 0, W - 1)
        corners_2d_clipped[:, 1] = np.clip(corners_2d_clipped[:, 1], 0, H - 1)
        
        if debug:
            x_min_clip, x_max_clip = corners_2d_clipped[:, 0].min(), corners_2d_clipped[:, 0].max()
            y_min_clip, y_max_clip = corners_2d_clipped[:, 1].min(), corners_2d_clipped[:, 1].max()
            print(f"      After clipping: x=[{x_min_clip}, {x_max_clip}], y=[{y_min_clip}, {y_max_clip}]")
            # Check how many points are still visible
            visible_x = ((corners_2d[:, 0] >= 0) & (corners_2d[:, 0] < W)).sum()
            visible_y = ((corners_2d[:, 1] >= 0) & (corners_2d[:, 1] < H)).sum()
            print(f"      Visible points: {visible_x}/{len(corners_2d)} in x, {visible_y}/{len(corners_2d)} in y")
        
        # Draw center point for reference
        center_2d = corners_2d_clipped.mean(axis=0).astype(int)
        cv2.circle(img, tuple(center_2d), 5, color, -1)
        
        if len(corners_2d_clipped) >= 4:
            front_pts = corners_2d_clipped[:4]
            # Only draw if at least some points are visible
            if (front_pts[:, 0] < W).any() and (front_pts[:, 1] < H).any():
                cv2.polylines(img, [front_pts], isClosed=True, color=color, thickness=thickness)
            if len(corners_2d_clipped) >= 8:
                back_pts = corners_2d_clipped[4:8]
                if (back_pts[:, 0] < W).any() and (back_pts[:, 1] < H).any():
                    cv2.polylines(img, [back_pts], isClosed=True, color=color, thickness=thickness)
                # Draw connecting lines only if both endpoints are reasonable
                for i in range(4):
                    if i < len(front_pts) and i < len(back_pts):
                        pt1, pt2 = front_pts[i], back_pts[i]
                        # Only draw if at least one point is in reasonable range
                        if (0 <= pt1[0] < W and 0 <= pt1[1] < H) or (0 <= pt2[0] < W and 0 <= pt2[1] < H):
                            cv2.line(img, tuple(pt1), tuple(pt2), color, thickness)
            if debug:
                print(f"      Successfully drew box with {len(corners_2d_clipped)} points")
        else:
            if debug:
                print(f"      Warning: Only {len(corners_2d_clipped)} valid points, need at least 4")
    except Exception as e:
        if debug:
            print(f"      Error drawing box: {e}")
            import traceback
            traceback.print_exc()
    return img

def compare_gt_pred(model, dataset, out_dir, num_samples=10, score_thr=0.01):
    """Compare GT and predictions."""
    os.makedirs(out_dir, exist_ok=True)
    
    model.eval()
    dataloader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=1,
        dist=False,
        shuffle=False
    )
    
    print(f"Comparing GT and predictions for {num_samples} samples...")
    
    sample_count = 0
    for i, data in enumerate(dataloader):
        if sample_count >= num_samples:
            break
        
        # Run inference
        with torch.no_grad():
            results = model(return_loss=False, rescale=True, **data)
        
        if results is None or not isinstance(results, list) or len(results) == 0:
            continue
        
        result = results[0]
        if result is None:
            continue
        
        # Debug: print result structure
        if sample_count < 3:
            print(f"  Sample {sample_count+1}: result keys: {list(result.keys())}")
        
        # Get predictions - handle different result formats
        boxes_3d = None
        scores_3d = None
        
        # Try different keys
        if 'boxes_3d' in result:
            boxes_3d = result['boxes_3d']
            scores_3d = result.get('scores_3d', None)
            if sample_count < 3:
                print(f"    Found boxes_3d in result, type: {type(boxes_3d)}")
        elif 'pts_bbox' in result and isinstance(result['pts_bbox'], dict):
            boxes_3d = result['pts_bbox'].get('boxes_3d', None)
            scores_3d = result['pts_bbox'].get('scores_3d', None)
            if sample_count < 3:
                print(f"    Found boxes_3d in pts_bbox, type: {type(boxes_3d)}")
        
        if boxes_3d is None:
            if sample_count < 3:
                print(f"  Sample {sample_count+1}: No boxes_3d found, result keys: {list(result.keys())}")
            continue
        
        # Convert to tensor if needed
        if isinstance(boxes_3d, list):
            if len(boxes_3d) == 0:
                if sample_count < 3:
                    print(f"    boxes_3d is empty list")
                boxes_3d = None
            else:
                boxes_3d = boxes_3d[0].tensor if hasattr(boxes_3d[0], 'tensor') else torch.stack(boxes_3d)
        
        if isinstance(scores_3d, list):
            scores_3d = torch.stack(scores_3d) if len(scores_3d) > 0 else torch.tensor([])
        
        # Check if boxes_3d is empty (LiDARInstance3DBoxes with 0 boxes)
        if boxes_3d is not None:
            if hasattr(boxes_3d, 'tensor'):
                if len(boxes_3d.tensor) == 0:
                    if sample_count < 3:
                        print(f"    boxes_3d (LiDARInstance3DBoxes) is empty (0 boxes)")
                    boxes_3d = None
            elif isinstance(boxes_3d, torch.Tensor):
                if boxes_3d.numel() == 0 or (boxes_3d.dim() > 0 and boxes_3d.shape[0] == 0):
                    if sample_count < 3:
                        print(f"    boxes_3d tensor is empty (shape: {boxes_3d.shape})")
                    boxes_3d = None
        
        # Debug: print box info
        if sample_count < 3:
            if boxes_3d is not None:
                if isinstance(boxes_3d, torch.Tensor):
                    print(f"    boxes_3d shape: {boxes_3d.shape}")
                elif hasattr(boxes_3d, 'tensor'):
                    print(f"    boxes_3d (LiDARInstance3DBoxes) tensor shape: {boxes_3d.tensor.shape}")
            if scores_3d is not None:
                if isinstance(scores_3d, torch.Tensor) and scores_3d.numel() > 0:
                    print(f"    scores_3d shape: {scores_3d.shape}, max: {scores_3d.max().item():.4f}")
                elif isinstance(scores_3d, torch.Tensor):
                    print(f"    scores_3d is empty (shape: {scores_3d.shape})")
        
        # Filter by score
        if boxes_3d is None:
            # No boxes to filter, continue to next sample but still visualize GT
            pass
        elif scores_3d is not None and isinstance(scores_3d, torch.Tensor) and scores_3d.numel() > 0:
            valid = scores_3d > score_thr
            if valid.any():
                if isinstance(boxes_3d, torch.Tensor):
                    boxes_3d = boxes_3d[valid]
                elif hasattr(boxes_3d, 'tensor'):
                    boxes_3d = boxes_3d[valid]
                scores_3d = scores_3d[valid]
                if sample_count < 3:
                    print(f"    After filtering: {valid.sum().item()} boxes above threshold {score_thr}")
            else:
                if sample_count < 3:
                    max_score = scores_3d.max().item() if scores_3d.numel() > 0 else 0.0
                    print(f"    No boxes above threshold {score_thr}, max score: {max_score:.4f}")
                boxes_3d = None
        
        # Get GT from dataset
        idx = dataset.indices[i] if hasattr(dataset, 'indices') else i
        if hasattr(dataset, 'data_infos') and idx < len(dataset.data_infos):
            info = dataset.data_infos[idx]
            gt_boxes_raw = info.get('gt_boxes', None)
        else:
            gt_boxes_raw = None
        
        # Get image
        if 'img' in data:
            imgs = data['img']
            if hasattr(imgs, 'data'):
                imgs = imgs.data
            if isinstance(imgs, list):
                imgs = imgs[0]
                if hasattr(imgs, 'data'):
                    imgs = imgs.data
            if isinstance(imgs, torch.Tensor):
                if imgs.dim() == 6:
                    img_tensor = imgs[0, 0, 0]
                elif imgs.dim() == 5:
                    img_tensor = imgs[0, 0]
                elif imgs.dim() == 4:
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
                continue
        else:
            continue
        
        # Get lidar2img
        lidar2img = None
        if 'img_metas' in data:
            img_metas = data['img_metas']
            if hasattr(img_metas, 'data'):
                img_metas = img_metas.data
            if isinstance(img_metas, list):
                img_metas = img_metas[0]
                if hasattr(img_metas, 'data'):
                    img_metas = img_metas.data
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
        
        if lidar2img is None:
            continue
        
        # Draw GT boxes (green)
        vis_img = img.copy()
        num_gt = 0
        debug_gt = (sample_count < 3)  # Debug first 3 samples
        if gt_boxes_raw is not None and len(gt_boxes_raw) > 0:
            gt_boxes_raw_np = gt_boxes_raw if isinstance(gt_boxes_raw, np.ndarray) else np.array(gt_boxes_raw)
            if gt_boxes_raw_np.ndim == 1:
                gt_boxes_raw_np = gt_boxes_raw_np.reshape(1, -1)
            gt_boxes_3d = LiDARInstance3DBoxes(gt_boxes_raw_np, box_dim=gt_boxes_raw_np.shape[-1], origin=(0.5, 0.5, 0.5))
            gt_boxes_tensor = gt_boxes_3d.tensor
            num_gt = len(gt_boxes_tensor)
            if debug_gt:
                print(f"    Drawing {num_gt} GT boxes...")
            for idx, box in enumerate(gt_boxes_tensor):
                if box.ndim == 1:
                    box = box.unsqueeze(0)
                if debug_gt:
                    # Print 3D box center and size: [x, y, z, w, l, h, ...]
                    box_np = box.cpu().numpy() if isinstance(box, torch.Tensor) else box
                    if box_np.shape[-1] >= 6:
                        print(f"      GT box {idx+1} 3D: center=({box_np[0, 0]:.2f}, {box_np[0, 1]:.2f}, {box_np[0, 4]:.2f}), size=({box_np[0, 2]:.2f}, {box_np[0, 3]:.2f}, {box_np[0, 5]:.2f})")
                    print(f"      Drawing GT box {idx+1}/{num_gt}...")
                vis_img = draw_3d_box_on_image(vis_img, box, lidar2img, color=(0, 255, 0), thickness=3, debug=debug_gt)
        
        # Draw predictions (red)
        num_pred = 0
        if boxes_3d is not None:
            debug_pred = (sample_count < 3)  # Debug first 3 samples
            if debug_pred:
                print(f"    Drawing {len(boxes_3d.tensor) if hasattr(boxes_3d, 'tensor') else len(boxes_3d)} prediction boxes...")
            
            # Handle different box formats
            if isinstance(boxes_3d, torch.Tensor):
                boxes_3d_np = boxes_3d.cpu().numpy()
                if boxes_3d_np.ndim == 1:
                    boxes_3d_np = boxes_3d_np.reshape(1, -1)
                num_pred = len(boxes_3d_np)
                for idx, box_tensor in enumerate(boxes_3d_np):
                    if box_tensor.ndim == 1:
                        box_tensor = box_tensor.reshape(1, -1)
                    if debug_pred:
                        # Print 3D box center and size: [x, y, z, w, l, h, ...]
                        print(f"      Pred box {idx+1} 3D: center=({box_tensor[0, 0]:.2f}, {box_tensor[0, 1]:.2f}, {box_tensor[0, 4]:.2f}), size=({box_tensor[0, 2]:.2f}, {box_tensor[0, 3]:.2f}, {box_tensor[0, 5]:.2f})")
                    box_tensor_torch = torch.from_numpy(box_tensor)
                    if debug_pred:
                        print(f"      Drawing pred box {idx+1}/{num_pred}...")
                    vis_img = draw_3d_box_on_image(vis_img, box_tensor_torch, lidar2img, color=(0, 0, 255), thickness=3, debug=debug_pred)
            elif hasattr(boxes_3d, 'tensor'):
                # LiDARInstance3DBoxes
                boxes_3d_tensor = boxes_3d.tensor
                num_pred = len(boxes_3d_tensor)
                for idx, box in enumerate(boxes_3d_tensor):
                    if box.ndim == 1:
                        box = box.unsqueeze(0)
                    if debug_pred:
                        # Print 3D box center and size: [x, y, z, w, l, h, ...]
                        box_np = box.cpu().numpy() if isinstance(box, torch.Tensor) else box
                        if box_np.shape[-1] >= 6:
                            print(f"      Pred box {idx+1} 3D: center=({box_np[0, 0]:.2f}, {box_np[0, 1]:.2f}, {box_np[0, 4]:.2f}), size=({box_np[0, 2]:.2f}, {box_np[0, 3]:.2f}, {box_np[0, 5]:.2f})")
                    if debug_pred:
                        print(f"      Drawing pred box {idx+1}/{num_pred}...")
                    vis_img = draw_3d_box_on_image(vis_img, box, lidar2img, color=(0, 0, 255), thickness=3, debug=debug_pred)
        
        # Add text
        cv2.putText(vis_img, f"GT: {num_gt} (green), Pred: {num_pred} (red)", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Save
        output_path = osp.join(out_dir, f'compare_{sample_count:04d}.jpg')
        cv2.imwrite(output_path, vis_img)
        print(f"  Sample {sample_count+1}: GT={num_gt}, Pred={num_pred} -> {output_path}")
        
        sample_count += 1
    
    print(f"\nComparison complete! Results saved to {out_dir}")

def parse_args():
    parser = argparse.ArgumentParser(description='Compare GT and predictions')
    parser.add_argument('config', help='config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--data-root', type=str, default='/workspace/data', help='data root')
    parser.add_argument('--ann-file', type=str, default='/workspace/data/ada_track_infos_val.pkl', help='ann file')
    parser.add_argument('--out-dir', type=str, default='work_dirs/compare_gt_pred', help='output dir')
    parser.add_argument('--num-samples', type=int, default=10, help='number of samples')
    parser.add_argument('--score-thr', type=float, default=0.01, help='score threshold')
    parser.add_argument('--device', type=str, default='cuda:0', help='device')
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Load config
    cfg = Config.fromfile(args.config)
    
    # Import plugin
    if hasattr(cfg, 'plugin') and cfg.plugin:
        if hasattr(cfg, 'plugin_dir'):
            if cfg.plugin_dir not in sys.path:
                sys.path.insert(0, cfg.plugin_dir)
        import plugin.track
    
    # Update data paths
    if hasattr(cfg.data, 'val'):
        cfg.data.val.data_root = args.data_root
        cfg.data.val.ann_file = args.ann_file
    elif hasattr(cfg.data, 'test'):
        cfg.data.test.data_root = args.data_root
        cfg.data.test.ann_file = args.ann_file
    
    # Build dataset
    if hasattr(cfg.data, 'val'):
        dataset = build_dataset(cfg.data.val)
    else:
        dataset = build_dataset(cfg.data.test)
    
    # Build model
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu', strict=False)
    
    # Lower thresholds for debugging
    if hasattr(model, 'track_base'):
        model.track_base.filter_score_thresh = 0.01
        model.track_base.score_thresh = 0.15
    
    model = MMDataParallel(model, device_ids=[0])
    model.eval()
    
    if hasattr(model, 'module') and hasattr(model.module, 'track_base'):
        model.module.track_base.filter_score_thresh = 0.01
        model.module.track_base.score_thresh = 0.15
    
    # Compare
    compare_gt_pred(model, dataset, args.out_dir, args.num_samples, args.score_thr)

if __name__ == '__main__':
    main()

