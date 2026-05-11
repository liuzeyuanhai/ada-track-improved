# -*- coding: utf-8 -*-
"""
DCFL核心组件 - 旋转框度量计算器
支持 IoU / IoF / GJSD / 中心距离 四种模式
"""

import torch
from .gaussian_utils import xy_wh_r_2_xy_sigma, get_gjsd


class RBboxMetrics2D:
    """2D旋转框度量计算器"""

    def __call__(self, bboxes1, bboxes2, mode='iou', is_aligned=False):
        """
        计算两组旋转框之间的度量

        Args:
            bboxes1 (torch.Tensor): shape (m, 5) 或 (m, 6)，格式 [cx, cy, w, h, angle, (score)]
            bboxes2 (torch.Tensor): shape (n, 5) 或 (n, 6)
            mode (str): 'iou' | 'iof' | 'gjsd' | 'center_distance2'
            is_aligned (bool): 如果True，m和n必须相等，返回shape (m,)

        Returns:
            torch.Tensor: shape (m, n) 或 (m,)
        """
        # 去掉score列
        if bboxes1.size(-1) == 6:
            bboxes1 = bboxes1[..., :5]
        if bboxes2.size(-1) == 6:
            bboxes2 = bboxes2[..., :5]

        rows = bboxes1.size(0)
        cols = bboxes2.size(0)

        if is_aligned:
            assert rows == cols

        if rows * cols == 0:
            return bboxes1.new(rows, 1) if is_aligned else bboxes1.new(rows, cols)

        if mode in ['iou', 'iof']:
            return self._box_iou_rotated(bboxes1, bboxes2, mode, is_aligned)

        elif mode == 'gjsd':
            g1 = xy_wh_r_2_xy_sigma(bboxes1)
            g2 = xy_wh_r_2_xy_sigma(bboxes2)
            gjsd = get_gjsd(g1, g2)
            similarity = 1 / (1 + gjsd)
            return similarity

        elif mode == 'center_distance2':
            center1 = bboxes1[..., :, None, :2]
            center2 = bboxes2[..., None, :, :2]
            diff = center1 - center2
            return diff[..., 0] ** 2 + diff[..., 1] ** 2 + 1e-6

        else:
            raise ValueError(f"Unsupported mode: {mode}")

    def _box_iou_rotated(self, bboxes1, bboxes2, mode, is_aligned):
        """
        计算旋转框IoU（需要mmcv.ops.box_iou_rotated）
        如果没有安装mmcv，可以用center_distance2或gjsd替代
        """
        try:
            from mmcv.ops import box_iou_rotated
            clamped1 = bboxes1.detach().clone()
            clamped2 = bboxes2.detach().clone()
            clamped1[:, 2:4].clamp_(min=1e-3)
            clamped2[:, 2:4].clamp_(min=1e-3)
            return box_iou_rotated(clamped1, clamped2, mode, is_aligned)
        except ImportError:
            raise ImportError(
                "box_iou_rotated requires mmcv.ops. "
                "Use mode='gjsd' or mode='center_distance2' as alternatives."
            )
