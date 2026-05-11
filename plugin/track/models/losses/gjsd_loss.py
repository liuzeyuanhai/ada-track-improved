# ------------------------------------------------------------------------
# GJSD Loss for tiny object detection in ADA-Track
# Reuses DCFL's Gaussian utilities (xy_wh_r_2_xy_sigma, get_gjsd)
# ------------------------------------------------------------------------

import torch
import torch.nn as nn
import sys
import os

# Add project root to path for dcfl_core import
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from dcfl_core.gaussian_utils import xy_wh_r_2_xy_sigma, get_gjsd
from mmdet.models.builder import LOSSES


@LOSSES.register_module()
class GJSDLoss(nn.Module):
    """Gaussian Jensen-Shannon Divergence loss for oriented bounding boxes.

    Converts 3D bounding box BEV projections to 2D Gaussian distributions
    and computes the symmetric GJSD as a regression loss.

    This is particularly effective for tiny objects where GIoU becomes
    unstable (IoU ~ 0 for small positional errors).

    Args:
        loss_weight (float): Weight of the GJSD loss term. Default 2.0.
        sigma_reg_weight (float): Regularization weight on sigma values
            to prevent uncertainty inflation. Default 0.1.
    """

    def __init__(self, loss_weight=2.0, sigma_reg_weight=0.1):
        super().__init__()
        self.loss_weight = loss_weight
        self.sigma_reg_weight = sigma_reg_weight

    def forward(self, pred_boxes, pred_gaussian, target_boxes, target_gaussian=None):
        """Compute GJSD loss between predicted and target boxes.

        Args:
            pred_boxes (Tensor): Predicted 3D boxes, shape (N, 10).
                Format: (cx, cy, w, l, cz, h, sin, cos, vx, vy).
            pred_gaussian (Tensor): Predicted Gaussian params, shape (N, 5).
                Format: (mu_x, mu_y, log_sigma_x, log_sigma_y, rho).
            target_boxes (Tensor): Target 3D boxes, shape (N, 9).
                Format: (cx, cy, w, l, cz, h, sin, cos, vx).
            target_gaussian (Tensor, optional): Pre-computed target Gaussian
                distribution. If None, computed from target_boxes BEV projection.

        Returns:
            dict: {'loss_gjsd': Tensor, 'loss_sigma_reg': Tensor}
        """
        if pred_boxes.numel() == 0:
            return {
                'loss_gjsd': pred_boxes.new_tensor(0.0),
                'loss_sigma_reg': pred_boxes.new_tensor(0.0),
            }

        # Convert 3D boxes to BEV rotated boxes: (cx, cy, w, l, theta)
        # pred_boxes format: (cx, cy, w.log(), l.log(), cz, h.log(), sin, cos, vx, vy)
        pred_bev = torch.stack([
            pred_boxes[:, 0],                          # cx
            pred_boxes[:, 1],                          # cy
            pred_boxes[:, 2].exp(),                    # w (from log space)
            pred_boxes[:, 3].exp(),                    # l (from log space)
            torch.atan2(pred_boxes[:, 6], pred_boxes[:, 7]),  # theta from sin/cos
        ], dim=-1)

        # target_boxes format: (cx, cy, w, l, cz, h, theta, vx, vy) normalized
        tgt_bev = torch.stack([
            target_boxes[:, 0],                        # cx
            target_boxes[:, 1],                        # cy
            target_boxes[:, 2],                        # w
            target_boxes[:, 3],                        # l
            target_boxes[:, 6],                        # theta (sin in normalized format)
        ], dim=-1)

        # Extract theta from target (stored as sine of angle after normalization)
        tgt_bev[:, 4] = torch.asin(target_boxes[:, 6].clamp(-1.0, 1.0))

        # Compute Gaussian distributions from BEV boxes
        pred_mu, pred_Sigma = xy_wh_r_2_xy_sigma(pred_bev)
        tgt_mu, tgt_Sigma = xy_wh_r_2_xy_sigma(tgt_bev)

        # Compute GJSD
        gjsd = get_gjsd((pred_mu, pred_Sigma), (tgt_mu, tgt_Sigma))
        loss_gjsd = self.loss_weight * gjsd.mean()

        # Sigma regularization: encourage small uncertainty
        sigma_x = pred_gaussian[:, 2].exp()
        sigma_y = pred_gaussian[:, 3].exp()
        loss_sigma_reg = self.sigma_reg_weight * (sigma_x + sigma_y).mean()

        return {
            'loss_gjsd': loss_gjsd,
            'loss_sigma_reg': loss_sigma_reg,
        }
