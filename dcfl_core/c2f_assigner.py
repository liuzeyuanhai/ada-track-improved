# -*- coding: utf-8 -*-
"""
DCFL核心组件 - 粗到精标签分配器 (C2F Assigner)
核心创新：topk粗分配 + topq精分配 + DGMM高斯约束
"""

import torch
from .gaussian_utils import xy_wh_r_2_xy_sigma, gaussian_constraint
from .rbbox_metrics import RBboxMetrics2D


class C2FAssigner:
    """
    粗到精标签分配器

    流程：
    1. 用GJSD距离计算所有anchor与GT的相似度
    2. 粗分配(topk)：每个GT取相似度最高的topk个anchor
    3. 精分配(topq)：用质量指标ψ=IoU+cls_score从topk中选topq个
    4. DGMM约束：用高斯分布剔除落在有效区域外的anchor

    Args:
        assign_metric (str): 分配度量，'gjsd' | 'iou'
        topk (int): 粗分配阶段每个GT选取的anchor数
        topq (int): 精分配阶段每个GT保留的anchor数
        constraint (str): 约束类型，'dgmm' | None
        gauss_thr (float): 高斯约束阈值，越大约束越松
        gpu_assign_thr (int): GT数量超过此值时在CPU上计算
    """

    def __init__(self,
                 assign_metric='gjsd',
                 topk=16,
                 topq=12,
                 constraint='dgmm',
                 gauss_thr=0.6,
                 gpu_assign_thr=1024):
        self.assign_metric = assign_metric
        self.topk = topk
        self.topq = topq
        self.constraint = constraint
        self.gauss_thr = gauss_thr
        self.gpu_assign_thr = gpu_assign_thr
        self.metric_calculator = RBboxMetrics2D()

    def assign(self, cls_scores, bbox_preds, anchors, gt_bboxes, gt_labels=None):
        """
        执行标签分配

        Args:
            cls_scores (torch.Tensor): 分类分数，shape (num_anchors, num_classes)
            bbox_preds (torch.Tensor): 预测框（已解码），shape (num_anchors, 5)
            anchors (torch.Tensor): anchor框，shape (num_anchors, 5)
            gt_bboxes (torch.Tensor): GT旋转框，shape (num_gt, 5)
            gt_labels (torch.Tensor): GT类别标签，shape (num_gt,)

        Returns:
            assigned_gt_inds (torch.Tensor): shape (num_anchors,)
                -1: 负样本, 0: 忽略, 1~num_gt: 正样本（对应GT索引+1）
            assigned_labels (torch.Tensor): shape (num_anchors,) 每个anchor的类别标签
        """
        device = anchors.device
        num_gts = gt_bboxes.shape[0]
        num_bboxes = anchors.shape[0]

        if num_gts == 0:
            assigned_gt_inds = torch.zeros(num_bboxes, dtype=torch.long, device=device)
            assigned_labels = torch.full((num_bboxes,), -1, dtype=torch.long, device=device)
            return assigned_gt_inds, assigned_labels

        # ========== Step1: 计算GT与anchor的相似度 ==========
        overlaps = self.metric_calculator(
            gt_bboxes, anchors, mode=self.assign_metric
        )  # shape: (num_gt, num_bboxes)

        # ========== Step2: 粗分配 (topk) ==========
        assigned_gt_inds = torch.full((num_bboxes,), -1, dtype=torch.long, device=device)

        # 每个anchor取最大相似度
        max_overlaps, _ = overlaps.max(dim=0)  # (num_bboxes,)

        # 相似度过低的标为负样本(0)
        assigned_gt_inds[(max_overlaps >= 0) & (max_overlaps < 0.8)] = 0

        # 每个GT取topk个最相似的anchor
        gt_max_overlaps, _ = overlaps.topk(self.topk, dim=1, largest=True, sorted=True)

        for i in range(num_gts):
            for j in range(self.topk):
                mask = overlaps[i, :] == gt_max_overlaps[i, j]
                assigned_gt_inds[mask] = i + 1

        # ========== Step3: 精分配 (topq) ==========
        # 取出候选正样本
        can_positive_mask = assigned_gt_inds > 0
        can_positive_inds = torch.nonzero(can_positive_mask, as_tuple=False).squeeze(-1)

        if can_positive_inds.numel() > 0:
            poscan = assigned_gt_inds[can_positive_inds]  # 每个候选正样本对应的GT索引(1-based)

            can_pos_scores = cls_scores[can_positive_inds]  # (num_can, num_classes)
            can_pos_cls, _ = can_pos_scores.max(dim=1)  # (num_can,) 每个候选的最大分类分数

            # 解码候选anchor的预测框
            can_bbox_pred = bbox_preds[can_positive_inds]  # (num_can, 5)

            # 计算候选anchor与对应GT的IoU
            can_pos_iou = self._compute_iou_per_pair(gt_bboxes, can_bbox_pred, poscan)

            # 质量指标 ψ = IoU + sigmoid(cls_score)
            can_pos_quality = can_pos_iou + can_pos_cls.sigmoid()

            # 构建per-GT的质量矩阵
            gt_poscan = torch.zeros(num_gts, can_pos_quality.size(0), device=device) - 100
            gt_poscan[poscan - 1, range(poscan.size(0))] = can_pos_quality

            # 每个GT取topq个最高质量的anchor
            topq = min(self.topq, can_pos_quality.size(0))
            _, gt_argmax_quality = gt_poscan.topk(topq, dim=1, largest=True, sorted=True)

            # 重置分配结果，只保留精分配的正样本
            can_other_mask = assigned_gt_inds <= 0
            assigned_gt_inds_init = assigned_gt_inds * can_other_mask

            assigned_pos_prior = torch.zeros(num_gts, topq, 5, device=device)
            for i in range(num_gts):
                for j in range(topq):
                    index = gt_argmax_quality[i, j]
                    remap_inds = can_positive_inds[index]
                    assigned_gt_inds_init[remap_inds] = assigned_gt_inds[remap_inds]
                    assigned_pos_prior[i, j, :] = anchors[remap_inds, :]

            assigned_gt_inds = assigned_gt_inds_init

            # ========== Step4: DGMM高斯约束 ==========
            if self.constraint == 'dgmm':
                pos_prior_mean = torch.mean(assigned_pos_prior[..., :2], dim=-2)
                gaussian = gaussian_constraint(
                    gt_bboxes, anchors, pos_prior_mean, self.gauss_thr
                )
                inside_flag = gaussian >= torch.exp(torch.tensor([-self.gauss_thr], device=device))
                inside_mask = inside_flag[range(num_bboxes), (assigned_gt_inds - 1).clamp(min=0)]
                assigned_gt_inds = assigned_gt_inds * inside_mask

        # ========== 分配类别标签 ==========
        assigned_labels = torch.full((num_bboxes,), -1, dtype=torch.long, device=device)
        pos_inds = torch.nonzero(assigned_gt_inds > 0, as_tuple=False).squeeze(-1)
        if pos_inds.numel() > 0 and gt_labels is not None:
            assigned_labels[pos_inds] = gt_labels[assigned_gt_inds[pos_inds] - 1]

        return assigned_gt_inds, assigned_labels

    def _compute_iou_per_pair(self, gt_bboxes, pred_bboxes, gt_indices):
        """
        计算每个候选框与其对应GT的IoU

        Args:
            gt_bboxes: (num_gt, 5)
            pred_bboxes: (num_can, 5)
            gt_indices: (num_can,) 每个候选框对应的GT索引(1-based)

        Returns:
            iou: (num_can,)
        """
        num_can = pred_bboxes.size(0)
        iou = torch.zeros(num_can, device=pred_bboxes.device)
        for i in range(num_can):
            gt_idx = gt_indices[i] - 1
            iou[i] = self._single_iou(gt_bboxes[gt_idx], pred_bboxes[i])
        return iou

    def _single_iou(self, box1, box2):
        """计算两个旋转框的IoU（简化的面积重叠估计）"""
        # 简化版：用中心距离的倒数作为IoU近似
        # 精确计算需要mmcv.ops.box_iou_rotated
        center_dist = torch.sqrt(((box1[:2] - box2[:2]) ** 2).sum() + 1e-6)
        size_sim = torch.min(box1[2] * box1[3], box2[2] * box2[3]) / \
                   (torch.max(box1[2] * box1[3], box2[2] * box2[3]) + 1e-6)
        return size_sim * torch.exp(-center_dist / 100)
