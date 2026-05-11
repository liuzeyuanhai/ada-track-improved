# -*- coding: utf-8 -*-
"""
DCFL核心组件包
从 mmrotate-dcfl (CVPR 2023) 提取的独立核心模块

核心组件:
  - gaussian_utils: 高斯分布转换、GJSD距离计算、DGMM约束
  - rbbox_metrics: 旋转框度量计算器 (IoU/GJSD/中心距离)
  - c2f_assigner: 粗到精标签分配器
  - dcfl_head: DCFL检测头 (集成DCN + C2F标签分配)

用法:
    from dcfl_core import C2FAssigner, RDCFLHead, RBboxMetrics2D
    from dcfl_core.gaussian_utils import xy_wh_r_2_xy_sigma, get_gjsd
"""

from .gaussian_utils import xy_wh_r_2_xy_sigma, get_gjsd, compute_gjsd_similarity, gaussian_constraint
from .rbbox_metrics import RBboxMetrics2D
from .c2f_assigner import C2FAssigner
from .dcfl_head import RDCFLHead

__all__ = [
    'xy_wh_r_2_xy_sigma',
    'get_gjsd',
    'compute_gjsd_similarity',
    'gaussian_constraint',
    'RBboxMetrics2D',
    'C2FAssigner',
    'RDCFLHead',
]
