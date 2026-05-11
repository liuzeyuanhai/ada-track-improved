# -*- coding: utf-8 -*-
"""
DCFL核心组件 - 检测头 (RDCFLHead)
基于Rotated RetinaNet，集成DCN可变形卷积和C2F标签分配
"""

import torch
import torch.nn as nn
from .c2f_assigner import C2FAssigner


class ConvBNReLU(nn.Module):
    """标准卷积+BN+ReLU"""
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class RDCFLHead(nn.Module):
    """
    DCFL检测头

    与标准Rotated RetinaNet的区别：
    1. 最后两层卷积使用DCN（可变形卷积），自适应感受野
    2. 使用C2FAssigner进行粗到精标签分配
    3. DCN的offset用于微调anchor位置

    Args:
        num_classes (int): 类别数（不含背景）
        in_channels (int): 输入特征通道数
        feat_channels (int): 中间特征通道数
        stacked_convs (int): 堆叠卷积层数
        num_anchors (int): 每个位置的anchor数
        dcn_assign (bool): 是否使用DCN
        topk (int): C2F粗分配的anchor数
        topq (int): C2F精分配的anchor数
        constraint (str): DGMM约束类型
        gauss_thr (float): 高斯约束阈值
    """

    def __init__(self,
                 num_classes,
                 in_channels=256,
                 feat_channels=256,
                 stacked_convs=4,
                 num_anchors=1,
                 dcn_assign=True,
                 dilation_rate=3,
                 topk=16,
                 topq=12,
                 constraint='dgmm',
                 gauss_thr=0.6):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.stacked_convs = stacked_convs
        self.num_anchors = num_anchors
        self.dcn_assign = dcn_assign
        self.dilation_rate = dilation_rate

        # C2F标签分配器
        self.assigner = C2FAssigner(
            assign_metric='gjsd',
            topk=topk,
            topq=topq,
            constraint=constraint,
            gauss_thr=gauss_thr
        )

        self._build_layers()

    def _build_layers(self):
        """构建分类和回归分支"""
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()

        if not self.dcn_assign:
            # 标准卷积
            for i in range(self.stacked_convs):
                chn = self.in_channels if i == 0 else self.feat_channels
                self.cls_convs.append(ConvBNReLU(chn, self.feat_channels))
                self.reg_convs.append(ConvBNReLU(chn, self.feat_channels))
        else:
            # 前N-2层用标准卷积，后2层用DCN
            for i in range(self.stacked_convs - 2):
                chn = self.in_channels if i == 0 else self.feat_channels
                self.cls_convs.append(ConvBNReLU(chn, self.feat_channels))
                self.reg_convs.append(ConvBNReLU(chn, self.feat_channels))

            # 第N-1层：DeformConv2d
            from mmcv.ops import DeformConv2d, ModulatedDeformConv2d
            self.reg_convs.append(
                DeformConv2d(self.feat_channels, self.feat_channels, 3, padding=1, bias=False)
            )
            self.cls_convs.append(
                DeformConv2d(self.feat_channels, self.feat_channels, 3, padding=1, bias=False)
            )

            # 第N层：ModulatedDeformConv2d
            self.reg_convs.append(
                ModulatedDeformConv2d(self.feat_channels, self.feat_channels, 3, padding=1, bias=False)
            )
            self.cls_convs.append(
                ModulatedDeformConv2d(self.feat_channels, self.feat_channels, 3, padding=1, bias=False)
            )

        # 输出头
        self.retina_cls = nn.Conv2d(self.feat_channels, self.num_anchors * self.num_classes, 3, padding=1)
        self.retina_reg = nn.Conv2d(self.feat_channels, self.num_anchors * 5, 3, padding=1)

    def forward_single(self, x):
        """
        单尺度特征的前向传播

        Args:
            x (torch.Tensor): 单尺度特征，shape (N, C, H, W)

        Returns:
            cls_score (torch.Tensor): 分类分数，shape (N, num_anchors*num_classes, H, W)
            bbox_pred (torch.Tensor): 框回归，shape (N, num_anchors*5, H, W)
            offsets (torch.Tensor): DCN偏移量，shape (N, 18, H, W)
        """
        cls_feat = x
        reg_feat = x

        if not self.dcn_assign:
            for cls_conv in self.cls_convs:
                cls_feat = cls_conv(cls_feat)
            for reg_conv in self.reg_convs:
                reg_feat = reg_conv(reg_feat)
        else:
            # 回归分支
            for reg_conv in self.reg_convs[:-2]:
                reg_feat = reg_conv(reg_feat)

            # 生成DCN初始采样位置
            init_t = torch.Tensor(reg_feat.size(0), 1, reg_feat.size(-2), reg_feat.size(-1))
            item = torch.ones_like(init_t, device=reg_feat.device) * (self.dilation_rate - 1)
            zeros = torch.zeros_like(item, device=reg_feat.device)
            sampling_loc = torch.cat((
                -item, -item, -item, zeros, -item, item,
                zeros, -item, zeros, zeros, zeros, item,
                item, -item, item, zeros, item, item
            ), dim=1)

            reg_feat = self.reg_convs[self.stacked_convs - 2](reg_feat, sampling_loc)
            reg_feat, offsets_reg, mask_reg = self.reg_convs[self.stacked_convs - 1](reg_feat)

            # 分类分支（复用reg的offset）
            for cls_conv in self.cls_convs[:-2]:
                cls_feat = cls_conv(cls_feat)
            cls_feat = self.cls_convs[self.stacked_convs - 2](cls_feat, sampling_loc)
            cls_feat = self.cls_convs[self.stacked_convs - 1](cls_feat, offsets_reg, mask_reg)

        cls_score = self.retina_cls(cls_feat)
        bbox_pred = self.retina_reg(reg_feat)

        return cls_score, bbox_pred, offsets_reg if self.dcn_assign else None

    def forward(self, feats):
        """
        多尺度特征的前向传播

        Args:
            feats (list[Tensor]): 多尺度特征列表

        Returns:
            cls_scores (list[Tensor]): 各尺度分类分数
            bbox_preds (list[Tensor]): 各尺度框回归
            offsets (list[Tensor]): 各尺度DCN偏移
        """
        cls_scores = []
        bbox_preds = []
        offsets_list = []

        for feat in feats:
            cls_score, bbox_pred, offset = self.forward_single(feat)
            cls_scores.append(cls_score)
            bbox_preds.append(bbox_pred)
            offsets_list.append(offset)

        return cls_scores, bbox_preds, offsets_list

    def get_targets(self, cls_scores, bbox_preds, anchors, gt_bboxes, gt_labels, offsets, featmap_sizes):
        """
        获取训练目标（标签分配）

        Args:
            cls_scores (list[Tensor]): 各尺度分类分数
            bbox_preds (list[Tensor]): 各尺度框回归
            anchors (list[Tensor]): 各尺度anchor
            gt_bboxes (list[Tensor]): 各图片的GT框
            gt_labels (list[Tensor]): 各图片的GT标签
            offsets (list[Tensor]): 各尺度DCN偏移
            featmap_sizes (list[tuple]): 各尺度特征图大小

        Returns:
            labels_list, label_weights_list, bbox_targets_list, bbox_weights_list
        """
        # 合并所有尺度的anchor
        flat_anchors = torch.cat(anchors)
        flat_cls_scores = torch.cat([
            s.permute(0, 2, 3, 1).reshape(-1, self.num_classes) for s in cls_scores
        ])
        flat_bbox_preds = torch.cat([
            b.permute(0, 2, 3, 1).reshape(-1, 5) for b in bbox_preds
        ])

        # 用DCN偏移微调anchor位置
        if offsets[0] is not None and self.dcn_assign:
            flat_offsets = torch.cat([o.reshape(18, -1) for o in offsets], dim=1)
            dy = flat_offsets[0::2].mean(dim=0)  # (num_anchors,)
            dx = flat_offsets[1::2].mean(dim=0)
            flat_anchors[:, 0] += dx
            flat_anchors[:, 1] += dy

        # 对每张图片执行C2F标签分配
        num_imgs = len(gt_bboxes)
        all_labels = []
        all_label_weights = []
        all_bbox_targets = []
        all_bbox_weights = []

        for i in range(num_imgs):
            assigned_gt_inds, assigned_labels = self.assigner.assign(
                flat_cls_scores, flat_bbox_preds, flat_anchors,
                gt_bboxes[i], gt_labels[i]
            )

            num_valid = flat_anchors.shape[0]
            labels = torch.full((num_valid,), self.num_classes, dtype=torch.long, device=flat_anchors.device)
            label_weights = torch.zeros(num_valid, device=flat_anchors.device)
            bbox_targets = torch.zeros_like(flat_anchors)
            bbox_weights = torch.zeros_like(flat_anchors)

            pos_inds = assigned_gt_inds > 0
            neg_inds = assigned_gt_inds == 0

            if pos_inds.any():
                labels[pos_inds] = assigned_labels[pos_inds]
                label_weights[pos_inds] = 1.0
                bbox_targets[pos_inds] = gt_bboxes[i][assigned_gt_inds[pos_inds] - 1]
                bbox_weights[pos_inds] = 1.0

            if neg_inds.any():
                label_weights[neg_inds] = 1.0

            all_labels.append(labels)
            all_label_weights.append(label_weights)
            all_bbox_targets.append(bbox_targets)
            all_bbox_weights.append(bbox_weights)

        return all_labels, all_label_weights, all_bbox_targets, all_bbox_weights
