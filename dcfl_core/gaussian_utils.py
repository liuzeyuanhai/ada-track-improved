# -*- coding: utf-8 -*-
"""
DCFL核心组件 - 高斯分布工具
从 mmrotate-dcfl 提取，用于将旋转框转换为二维高斯分布
"""

import torch


def xy_wh_r_2_xy_sigma(xywhr):
    """
    将旋转框 (x, y, w, h, θ) 转换为二维高斯分布 N(μ, Σ)

    Args:
        xywhr (torch.Tensor): 旋转框，shape (..., 5)，格式为 [cx, cy, w, h, angle]

    Returns:
        xy (torch.Tensor): 高斯分布均值（中心点），shape (..., 2)
        sigma (torch.Tensor): 协方差矩阵，shape (..., 2, 2)
    """
    _shape = xywhr.shape
    assert _shape[-1] == 5

    xy = xywhr[..., :2]  # 中心坐标
    wh = xywhr[..., 2:4].clamp(min=1e-7, max=1e7).reshape(-1, 2)  # 宽高
    r = xywhr[..., 4]  # 旋转角度

    cos_r = torch.cos(r)
    sin_r = torch.sin(r)

    # 旋转矩阵 R
    R = torch.stack((cos_r, -sin_r, sin_r, cos_r), dim=-1).reshape(-1, 2, 2)

    # 缩放矩阵 S = 0.5 * diag(w, h)
    S = 0.5 * torch.diag_embed(wh)

    # 协方差矩阵 Σ = R · S² · R^T
    sigma = R.bmm(S.square()).bmm(R.permute(0, 2, 1)).reshape(_shape[:-1] + (2, 2))

    return xy, sigma


def get_gjsd(pred, target, alpha=0.5):
    """
    计算两个高斯分布之间的 Generalized Jensen-Shannon Divergence (GJSD)

    Args:
        pred: tuple (xy_p, Sigma_p) - 预测框的高斯分布
        target: tuple (xy_t, Sigma_t) - GT框的高斯分布
        alpha: 混合系数，默认0.5（标准JSD）

    Returns:
        gjsd (torch.Tensor): GJSD距离值
    """
    xy_p, Sigma_p = pred
    xy_t, Sigma_t = target

    Sigma_p = Sigma_p.reshape(-1, 2, 2)
    Sigma_t = Sigma_t.reshape(-1, 2, 2)

    xy_p = xy_p[..., :, None, :2]
    xy_t = xy_t[..., None, :, :2]

    # 求逆矩阵
    Sigma_p_inv = torch.stack((
        Sigma_p[..., 1, 1], -Sigma_p[..., 0, 1],
        -Sigma_p[..., 1, 0], Sigma_p[..., 0, 0]
    ), dim=-1).reshape(-1, 2, 2)
    Sigma_p_inv = Sigma_p_inv / Sigma_p.det().unsqueeze(-1).unsqueeze(-1)

    Sigma_t_inv = torch.stack((
        Sigma_t[..., 1, 1], -Sigma_t[..., 0, 1],
        -Sigma_t[..., 1, 0], Sigma_t[..., 0, 0]
    ), dim=-1).reshape(-1, 2, 2)
    Sigma_t_inv = Sigma_t_inv / Sigma_t.det().unsqueeze(-1).unsqueeze(-1)

    Sigma_p = Sigma_p[..., :, None, :2, :2]
    Sigma_p_inv = Sigma_p_inv[..., :, None, :2, :2]
    Sigma_t = Sigma_t[..., None, :, :2, :2]
    Sigma_t_inv = Sigma_t_inv[..., None, :, :2, :2]

    # 混合分布的协方差
    Sigma_alpha_ori = (1 - alpha) * Sigma_p_inv + alpha * Sigma_t_inv

    Sigma_alpha = torch.stack((
        Sigma_alpha_ori[..., 1, 1], -Sigma_alpha_ori[..., 0, 1],
        -Sigma_alpha_ori[..., 1, 0], Sigma_alpha_ori[..., 0, 0]
    ), dim=-1).reshape(Sigma_alpha_ori.size(0), Sigma_alpha_ori.size(1), 2, 2)
    Sigma_alpha = Sigma_alpha / Sigma_alpha_ori.det().unsqueeze(-1).unsqueeze(-1)

    Sigma_alpha_inv = torch.stack((
        Sigma_alpha[..., 1, 1], -Sigma_alpha[..., 0, 1],
        -Sigma_alpha[..., 1, 0], Sigma_alpha[..., 0, 0]
    ), dim=-1).reshape(Sigma_alpha.size(0), Sigma_alpha.size(1), 2, 2)
    Sigma_alpha_inv = Sigma_alpha_inv / Sigma_alpha.det().unsqueeze(-1).unsqueeze(-1)

    # 混合均值
    xy_p = xy_p.unsqueeze(-1)
    xy_t = xy_t.unsqueeze(-1)

    mu_alpha_1 = (1 - alpha) * Sigma_p_inv.matmul(xy_p) + alpha * Sigma_t_inv.matmul(xy_t)
    mu_alpha = Sigma_alpha.matmul(mu_alpha_1)

    # GJSD第一部分：均值差异
    first_part = (
        (1 - alpha) * xy_p.permute(0, 1, 3, 2).matmul(Sigma_p_inv).matmul(xy_p)
        + alpha * xy_t.permute(0, 1, 3, 2).matmul(Sigma_t_inv).matmul(xy_t)
        - mu_alpha.permute(0, 1, 3, 2).matmul(Sigma_alpha_inv).matmul(mu_alpha)
    )

    # GJSD第二部分：协方差差异
    second_part = ((Sigma_p.det() ** (1 - alpha)) * (Sigma_t.det() ** alpha)) / Sigma_alpha.det()
    second_part = second_part.log()

    if first_part.is_cuda:
        gjsd = 0.5 * (first_part.half().squeeze(-1).squeeze(-1) + second_part.half())
    else:
        gjsd = 0.5 * (first_part.squeeze(-1).squeeze(-1) + second_part)

    return gjsd


def compute_gjsd_similarity(bboxes1, bboxes2):
    """
    计算两组旋转框之间的GJSD相似度

    Args:
        bboxes1 (torch.Tensor): shape (m, 5)，格式 [cx, cy, w, h, angle]
        bboxes2 (torch.Tensor): shape (n, 5)，格式 [cx, cy, w, h, angle]

    Returns:
        similarity (torch.Tensor): shape (m, n)，值域 (0, 1]，越大越相似
    """
    g1 = xy_wh_r_2_xy_sigma(bboxes1)
    g2 = xy_wh_r_2_xy_sigma(bboxes2)
    gjsd = get_gjsd(g1, g2)
    similarity = 1 / (1 + gjsd)
    return similarity


def gaussian_constraint(gt_bboxes, anchor_bboxes, pos_prior_mean, gauss_thr=0.6):
    """
    DGMM高斯约束：判断anchor是否落在GT高斯分布的有效区域内

    Args:
        gt_bboxes (torch.Tensor): GT旋转框，shape (num_gt, 5)
        anchor_bboxes (torch.Tensor): anchor框，shape (num_anchors, 5)
        pos_prior_mean (torch.Tensor): 正样本均值，shape (num_gt, 2)
        gauss_thr (float): 高斯阈值，越大约束越松

    Returns:
        gaussian (torch.Tensor): shape (num_gt, num_anchors)，每个anchor对每个GT的概率值
    """
    xy_gt, sigma_t = xy_wh_r_2_xy_sigma(gt_bboxes)
    xy_a = anchor_bboxes[..., :2]
    xy_pt = pos_prior_mean

    xy_gt = xy_gt[..., None, :, :2].unsqueeze(-1)
    xy_pt = xy_pt[..., None, :, :2].unsqueeze(-1)
    xy_a = xy_a[..., :, None, :2].unsqueeze(-1)

    # 求GT协方差的逆
    inv_sigma_t = torch.stack((
        sigma_t[..., 1, 1], -sigma_t[..., 0, 1],
        -sigma_t[..., 1, 0], sigma_t[..., 0, 0]
    ), dim=-1).reshape(-1, 2, 2)
    inv_sigma_t = inv_sigma_t / sigma_t.det().unsqueeze(-1).unsqueeze(-1)

    # anchor到GT中心的高斯概率
    gaussian_gt = torch.exp(
        -0.5 * (xy_a - xy_gt).permute(0, 1, 3, 2).matmul(inv_sigma_t).matmul(xy_a - xy_gt)
    ).squeeze(-1).squeeze(-1)

    # anchor到正样本均值的高斯概率
    gaussian_pt = torch.exp(
        -0.5 * (xy_a - xy_pt).permute(0, 1, 3, 2).matmul(inv_sigma_t).matmul(xy_a - xy_pt)
    ).squeeze(-1).squeeze(-1)

    # 混合：70%来自GT + 30%来自正样本均值
    gaussian = 0.7 * gaussian_gt + 0.3 * gaussian_pt

    return gaussian
