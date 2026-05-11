# -*- coding: utf-8 -*-
"""
DCFL核心组件使用示例
展示如何将C2F标签分配和GJSD度量集成到你自己的项目中
"""

import torch
from dcfl_core import (
    C2FAssigner,
    RBboxMetrics2D,
    xy_wh_r_2_xy_sigma,
    get_gjsd,
    compute_gjsd_similarity,
)


def example_1_gjsd_similarity():
    """Example 1: GJSD similarity"""
    print("=" * 50)
    print("Example 1: GJSD Similarity")
    print("=" * 50)

    box1 = torch.tensor([[100.0, 200.0, 8.0, 4.0, 0.5]])
    box2 = torch.tensor([[102.0, 198.0, 10.0, 5.0, 0.4]])
    box3 = torch.tensor([[500.0, 500.0, 100.0, 100.0, 0.0]])

    sim_12 = compute_gjsd_similarity(box1, box2)
    sim_13 = compute_gjsd_similarity(box1, box3)

    print(f"box1: {box1.tolist()}")
    print(f"box2: {box2.tolist()} (close to box1)")
    print(f"box3: {box3.tolist()} (far from box1)")
    print(f"GJSD(box1, box2) = {sim_12.item():.4f}  (should be ~1)")
    print(f"GJSD(box1, box3) = {sim_13.item():.4f}  (should be ~0)")


def example_2_batch_similarity():
    """Example 2: batch similarity matrix"""
    print("\n" + "=" * 50)
    print("Example 2: Batch GJSD Similarity Matrix")
    print("=" * 50)

    gt_boxes = torch.tensor([
        [100.0, 200.0, 8.0, 4.0, 0.5],
        [300.0, 400.0, 16.0, 8.0, 1.0],
        [500.0, 100.0, 4.0, 4.0, 0.0],
    ])

    anchor_boxes = torch.tensor([
        [102.0, 198.0, 10.0, 5.0, 0.4],
        [150.0, 250.0, 20.0, 20.0, 0.0],
        [305.0, 395.0, 14.0, 9.0, 0.8],
        [500.0, 100.0, 5.0, 5.0, 0.1],
        [800.0, 800.0, 50.0, 50.0, 0.0],
    ])

    similarity = compute_gjsd_similarity(gt_boxes, anchor_boxes)

    print(f"GT: {len(gt_boxes)}, Anchor: {len(anchor_boxes)}")
    print(f"Similarity matrix shape: {similarity.shape}")
    print(f"\nSimilarity matrix (higher = better match):")
    for i in range(len(gt_boxes)):
        row = [f"{similarity[i, j].item():.3f}" for j in range(len(anchor_boxes))]
        print(f"  GT{i}: [{', '.join(row)}]")


def example_3_c2f_assigner():
    """Example 3: C2F label assigner"""
    print("\n" + "=" * 50)
    print("Example 3: C2F Label Assignment")
    print("=" * 50)

    assigner = C2FAssigner(
        assign_metric='gjsd',
        topk=16,
        topq=12,
        constraint='dgmm',
        gauss_thr=0.6
    )

    num_classes = 5

    # Create anchors that are close to GT so we get positive samples
    gt_bboxes = torch.tensor([
        [100.0, 200.0, 8.0, 4.0, 0.5],
        [300.0, 400.0, 16.0, 8.0, 1.0],
    ])
    gt_labels = torch.tensor([0, 2])

    # Generate anchors: some close to GT (positive), some random (negative)
    close_anchors = gt_bboxes.clone()
    close_anchors[:, :2] += torch.randn(2, 2) * 2  # small offset
    close_anchors[:, 2:4] += torch.randn(2, 2) * 1  # small size change

    random_anchors = torch.cat([
        torch.rand(98, 2) * 1000,
        torch.rand(98, 2) * 50 + 5,
        torch.rand(98, 1) * 3.14,
    ], dim=1)

    anchors = torch.cat([close_anchors, random_anchors], dim=0)
    num_anchors = anchors.shape[0]

    cls_scores = torch.randn(num_anchors, num_classes)
    bbox_preds = anchors.clone()

    assigned_gt_inds, assigned_labels = assigner.assign(
        cls_scores, bbox_preds, anchors, gt_bboxes, gt_labels
    )

    num_pos = (assigned_gt_inds > 0).sum().item()
    num_neg = (assigned_gt_inds == 0).sum().item()
    num_ignore = (assigned_gt_inds < 0).sum().item()

    print(f"Total anchors: {num_anchors}")
    print(f"Positive samples: {num_pos}")
    print(f"Negative samples: {num_neg}")
    print(f"Ignored: {num_ignore}")

    if num_pos > 0:
        pos_inds = (assigned_gt_inds > 0).nonzero(as_tuple=False).squeeze()
        print(f"Positive anchor indices: {pos_inds.tolist()}")
        print(f"Assigned GT indices: {assigned_gt_inds[pos_inds].tolist()}")
        print(f"Assigned class labels: {assigned_labels[pos_inds].tolist()}")
    else:
        print("No positive samples assigned (try adjusting gauss_thr or topk)")


def example_4_metric_calculator():
    """Example 4: metric calculator"""
    print("\n" + "=" * 50)
    print("Example 4: Metric Calculator")
    print("=" * 50)

    calculator = RBboxMetrics2D()

    box1 = torch.tensor([[100.0, 200.0, 8.0, 4.0, 0.5]])
    box2 = torch.tensor([[102.0, 198.0, 10.0, 5.0, 0.4]])

    gjsd_sim = calculator(box1, box2, mode='gjsd')
    print(f"GJSD similarity: {gjsd_sim.item():.4f}")

    center_dist = calculator(box1, box2, mode='center_distance2')
    print(f"Center distance^2: {center_dist.item():.2f}")


def example_5_integrate_template():
    """Example 5: integration template"""
    print("\n" + "=" * 50)
    print("Example 5: Integration Template")
    print("=" * 50)

    print('''
# === How to integrate C2F assigner into your project ===

from dcfl_core import C2FAssigner

# 1. Init assigner
assigner = C2FAssigner(
    assign_metric='gjsd',
    topk=16,
    topq=12,
    constraint='dgmm',
    gauss_thr=0.6
)

# 2. In training loop, after model forward:
assigned_gt_inds, assigned_labels = assigner.assign(
    cls_scores=cls_scores,      # (num_anchors, num_classes)
    bbox_preds=bbox_preds,      # (num_anchors, 5)
    anchors=anchors,            # (num_anchors, 5)
    gt_bboxes=gt_bboxes,       # (num_gt, 5)
    gt_labels=gt_labels         # (num_gt,)
)

# 3. Compute loss based on assignment:
pos_mask = assigned_gt_inds > 0
neg_mask = assigned_gt_inds == 0

# cls_loss: use assigned_labels for pos, background for neg
# reg_loss: only compute on positive samples
''')


if __name__ == '__main__':
    example_1_gjsd_similarity()
    example_2_batch_similarity()
    example_3_c2f_assigner()
    example_4_metric_calculator()
    example_5_integrate_template()
