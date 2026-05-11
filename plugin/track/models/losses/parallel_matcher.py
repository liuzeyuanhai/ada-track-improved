# ------------------------------------------------------------------------
# ADA-Track
# Copyright (c) 2024 Shuxiao Ding. All Rights Reserved.
# ------------------------------------------------------------------------

import sys
import os
import torch
import torch.nn.functional as F
from torchvision.ops import sigmoid_focal_loss
from mmdet.models.builder import LOSSES

_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
from dcfl_core.gaussian_utils import xy_wh_r_2_xy_sigma, get_gjsd, gaussian_constraint

from .clip_matcher import ClipMatcher
from ...core.structures import Instances

@LOSSES.register_module()
class ParallelMatcher(ClipMatcher):
    def __init__(self,
                 loss_asso=dict(
                 type='FocalLoss',
                 use_sigmoid=True,
                 gamma=1.0,
                 alpha=-1,
                 loss_weight=1.0),
                 loss_gjsd=None,
                 **kwargs):
        super(ParallelMatcher, self).__init__(**kwargs)
        self.loss_asso_config = loss_asso
        self.loss_gjsd_config = loss_gjsd

    def step(self):
        self._step()

    def match_for_track_queries(self, track_instances: Instances, dec_lvl: int):
        gt_instances_i = self.gt_instances[self._current_frame_idx]

        obj_idxes = gt_instances_i.obj_ids
        obj_idxes_list = obj_idxes.detach().cpu().numpy().tolist()
        obj_idx_to_gt_idx = {obj_idx: gt_idx for gt_idx,
                             obj_idx in enumerate(obj_idxes_list)}
        outputs_i = {
            'pred_logits': track_instances.pred_logits.unsqueeze(0),
            'pred_boxes': track_instances.pred_boxes.unsqueeze(0),
        }

        for j in range(len(track_instances)):
            obj_id = track_instances.obj_idxes[j].item()
            if obj_id in obj_idx_to_gt_idx:
                track_instances.matched_gt_idxes[j] = obj_idx_to_gt_idx[obj_id]
            else:
                track_instances.matched_gt_idxes[j] = -1

        full_track_idxes = torch.arange(
            len(track_instances), dtype=torch.long).to(track_instances.pred_logits.device)

        matched_indices = torch.stack(
            [full_track_idxes, track_instances.matched_gt_idxes], dim=1).to(
            track_instances.pred_logits.device)

        for loss in self.losses:
            refine_loss = self.get_loss(loss,
                                        outputs=outputs_i,
                                        gt_instances=[gt_instances_i],
                                        indices=[
                                            (matched_indices[:, 0], matched_indices[:, 1])],
                                        )
        
            self.losses_dict.update(
                    {'frame_{}_track_{}_{}'.format(self._current_frame_idx, key, dec_lvl): value 
                    for key, value in refine_loss.items()})

        return track_instances

    def match_for_detection_queries(self, detection_instances: Instances, dec_lvl: int):
        gt_instances_i = self.gt_instances[self._current_frame_idx]

        outputs_i = {
            'pred_logits': detection_instances.pred_logits.unsqueeze(0),
            'pred_boxes': detection_instances.pred_boxes.unsqueeze(0),
        }

        # [num_new_matched, 2]
        pred_idx, gt_idx = self.matcher.assign(
            outputs_i['pred_boxes'][0], outputs_i['pred_logits'][0],
            gt_instances_i.boxes, gt_instances_i.labels)
        
        matched_indices = None
        if pred_idx is not None:
            detection_instances.obj_idxes[pred_idx] = gt_instances_i.obj_ids[gt_idx].long()
            detection_instances.matched_gt_idxes[pred_idx] = gt_idx

            matched_indices = torch.stack([pred_idx, gt_idx], dim=1)

            for loss in self.losses:
                detetecion_loss = self.get_loss(loss,
                                                outputs=outputs_i,
                                                gt_instances=[gt_instances_i],
                                                indices=[
                                                    (matched_indices[:, 0], matched_indices[:, 1])],
                                                )
                
                self.losses_dict.update(
                    {'frame_{}_det_{}_{}'.format(self._current_frame_idx, key, dec_lvl): value
                        for key, value in detetecion_loss.items()})

        return detection_instances
    
    def match_for_association(self, detection_instances, track_instances, 
                              affinity, edge_index_cross, dec_lvl):
        # Generate target of association for each edge
        det_gt = detection_instances.obj_idxes
        track_gt = track_instances.obj_idxes

        det_gt_scattered = det_gt[edge_index_cross[1, :]]
        track_gt_scattered = track_gt[edge_index_cross[0, :]]

        valid_det = (det_gt_scattered >= 0)
        valid_track = (track_gt_scattered >= 0)
        valid_mask = torch.logical_and(valid_track, valid_det).float()

        target = torch.eq(track_gt_scattered, det_gt_scattered)
        target = torch.logical_and(target, valid_mask).float().unsqueeze(1)

        # Compute loss
        # TODO: Currently the association loss is computed only if edges exist
        association_loss = torch.zeros(1, dtype=torch.float, device=affinity.device)
        if affinity.size(0) != 0:
            association_loss += self.loss_asso_config['loss_weight'] * sigmoid_focal_loss(
                affinity, target, alpha=self.loss_asso_config['alpha'], 
                gamma=self.loss_asso_config['gamma'], reduction='mean'
            )

        self.losses_dict.update(
                        {'frame_{}_asso_loss_{}'.format(self._current_frame_idx, dec_lvl): association_loss})
        
    def match_for_association_with_scene_tioken(self, detection_instances, track_instances, 
                              affinity, edge_index_cross, dec_lvl):
        # Generate target of association for each edge
        det_gt = detection_instances.obj_idxes
        track_gt = track_instances.obj_idxes

        # obj_idxes = -3 means it is a bullshit token
        track_gt = torch.cat([-3 * torch.ones(1, dtype=track_gt.dtype, device=track_gt.device), track_gt])

        det_gt_scattered = det_gt[edge_index_cross[1, :]]
        track_gt_scattered = track_gt[edge_index_cross[0, :]]

        valid_det_scattered = (det_gt_scattered >= 0)
        valid_track_scattered = (track_gt_scattered >= 0)
        valid_mask = torch.logical_and(valid_track_scattered, valid_det_scattered).float()

        target = torch.eq(track_gt_scattered, det_gt_scattered)
        target = torch.logical_and(target, valid_mask)

        # Find detections with an obj idx but is unmatched with a track
        valid_det = (det_gt >= 0)
        valid_det_idx = valid_det.nonzero().squeeze(1)
        matched_det_idx = edge_index_cross[1, target]

        matched_det_mask = torch.isin(valid_det_idx, matched_det_idx)
        unmatched_det_idx = valid_det_idx[~matched_det_mask]

        unmatched_det_scattered = torch.isin(edge_index_cross[1, :], unmatched_det_idx)
        is_scene_token = (track_gt_scattered == -3)
        target_scene_token = torch.logical_and(unmatched_det_scattered, is_scene_token)

        target = torch.logical_or(target, target_scene_token)

        # print('#' * 30)
        # print('num track origin', len(track_instances))
        # print('num det', len(detection_instances))
        # print('matched_det_idx', matched_det_idx.size())
        # print('valid_det_idx', valid_det.count_nonzero())
        # print('unmatched_det_scattered', unmatched_det_scattered.count_nonzero())
        # print('target_scene_token', target_scene_token.count_nonzero())
        # print('final_target', final_target.count_nonzero())
        # print('#' * 30)
        # assert valid_det.count_nonzero() == final_target.count_nonzero()

        target = target.float().unsqueeze(1)
        
        # Compute loss
        # TODO: Currently the association loss is computed only if edges exist
        association_loss = torch.zeros(1, dtype=torch.float, device=affinity.device)
        if affinity.size(0) != 0:
            association_loss += self.loss_asso_config['loss_weight'] * sigmoid_focal_loss(
                affinity, target, alpha=self.loss_asso_config['alpha'], 
                gamma=self.loss_asso_config['gamma'], reduction='mean'
            )

            if 'softmax_loss_weight' in self.loss_asso_config:
                target = target.reshape([len(track_instances) + 1, len(detection_instances)])
                affinity = affinity.reshape([len(track_instances) + 1, len(detection_instances)])

                softmax_asso_loss = self.loss_asso_config['loss_weight'] * F.cross_entropy(affinity.permute(1, 0), target.permute(1, 0))
                self.losses_dict.update(
                        {'frame_{}_asso_loss_softmax_{}'.format(self._current_frame_idx, dec_lvl): softmax_asso_loss})

        self.losses_dict.update(
                        {'frame_{}_asso_loss_{}'.format(self._current_frame_idx, dec_lvl): association_loss})

    def match_for_detection_queries_c2f(
        self, detection_instances, dec_lvl, mode='topk',
        topk=16, topq=12, gauss_thr=0.6
    ):
        """C2F (Coarse-to-Fine) matching for detection queries.

        Replaces Hungarian matching on early decoder layers to ensure
        tiny objects receive sufficient positive samples.

        Args:
            detection_instances: Current detection query instances (Instances)
            dec_lvl: Decoder layer index (0-5)
            mode: 'topk' for coarse (L0-1), 'topq' for fine (L2-3),
                  'hungarian' for final (L4-5, delegates to parent)
            topk: Number of queries per GT for coarse assignment
            topq: Number of queries per GT for fine assignment
            gauss_thr: DGMM constraint threshold
        """
        if mode == 'hungarian':
            return self.match_for_detection_queries(detection_instances, dec_lvl)

        gt_instances_i = self.gt_instances[self._current_frame_idx]
        num_gt = len(gt_instances_i)
        num_q = len(detection_instances)

        if num_gt == 0 or num_q == 0:
            return detection_instances

        device = detection_instances.pred_logits.device

        # Build BEV box representations for GJSD distance computation
        pred_boxes_decoded = detection_instances.pred_boxes  # (num_q, 10)

        # Extract BEV parameters for GJSD
        pred_bev = torch.stack([
            pred_boxes_decoded[:, 0],
            pred_boxes_decoded[:, 1],
            pred_boxes_decoded[:, 2].exp(),
            pred_boxes_decoded[:, 3].exp(),
            torch.atan2(pred_boxes_decoded[:, 6], pred_boxes_decoded[:, 7]),
        ], dim=-1)  # (num_q, 5)

        gt_boxes = gt_instances_i.boxes  # (num_gt, 9)
        gt_bev = torch.stack([
            gt_boxes[:, 0],
            gt_boxes[:, 1],
            gt_boxes[:, 2],
            gt_boxes[:, 3],
            torch.asin(gt_boxes[:, 6].clamp(-1.0, 1.0)),
        ], dim=-1)  # (num_gt, 5)

        # Compute GJSD distance matrix
        pred_mu, pred_Sigma = xy_wh_r_2_xy_sigma(pred_bev)
        gt_mu, gt_Sigma = xy_wh_r_2_xy_sigma(gt_bev)
        gjsd_matrix = get_gjsd(
            (pred_mu, pred_Sigma),
            (gt_mu, gt_Sigma)
        )
        gjsd_matrix = gjsd_matrix.T  # (num_gt, num_q)

        cls_scores = detection_instances.pred_logits.sigmoid().max(dim=-1).values

        if mode == 'topk':
            k = min(topk, num_q)
            _, topk_indices = gjsd_matrix.topk(k=k, dim=1, largest=False)
            assigned_q_indices = topk_indices.reshape(-1)
            assigned_gt_indices = torch.arange(num_gt, device=device).repeat_interleave(
                topk_indices.size(1))

            # Deduplicate: each query gets its best GT
            q_to_best_gt = {}
            for gt_i, q_i in zip(assigned_gt_indices.tolist(), assigned_q_indices.tolist()):
                if q_i not in q_to_best_gt or gjsd_matrix[gt_i, q_i] < gjsd_matrix[q_to_best_gt[q_i], q_i]:
                    q_to_best_gt[q_i] = gt_i

            if len(q_to_best_gt) > 0:
                pred_idx = torch.tensor(list(q_to_best_gt.keys()), device=device)
                gt_idx = torch.tensor([q_to_best_gt[q] for q in q_to_best_gt.keys()], device=device)
            else:
                pred_idx = None
                gt_idx = None

        elif mode == 'topq':
            k = min(topk, num_q)
            _, topk_indices = gjsd_matrix.topk(k=k, dim=1, largest=False)

            quality_scores = torch.full((num_gt, num_q), float('-inf'), device=device)
            for gt_i in range(num_gt):
                candidates = topk_indices[gt_i]
                quality_scores[gt_i, candidates] = (
                    -gjsd_matrix[gt_i, candidates] + cls_scores[candidates]
                )

            keep_mask = torch.zeros(num_gt, num_q, dtype=torch.bool, device=device)
            for gt_i in range(num_gt):
                candidates = topk_indices[gt_i]
                candidate_scores = quality_scores[gt_i, candidates]
                q = min(topq, len(candidates))
                if q > 0:
                    _, best_k = candidate_scores.topk(k=q, largest=True)
                    keep_mask[gt_i, candidates[best_k]] = True

            # DGMM constraint
            pos_prior_mean = gt_mu
            gauss_probs = gaussian_constraint(gt_bev, pred_bev, pos_prior_mean, gauss_thr=gauss_thr)
            keep_mask = keep_mask & (gauss_probs > gauss_thr)

            matched_pairs = keep_mask.nonzero(as_tuple=False)
            if matched_pairs.size(0) > 0:
                pred_idx = matched_pairs[:, 1]
                gt_idx = matched_pairs[:, 0]
            else:
                pred_idx = None
                gt_idx = None

        # Assign and compute losses
        if pred_idx is not None and pred_idx.numel() > 0:
            detection_instances.obj_idxes[pred_idx] = gt_instances_i.obj_ids[gt_idx].long()
            detection_instances.matched_gt_idxes[pred_idx] = gt_idx

            matched_indices = torch.stack([pred_idx, gt_idx], dim=1)
            outputs_i = {
                'pred_logits': detection_instances.pred_logits.unsqueeze(0),
                'pred_boxes': detection_instances.pred_boxes.unsqueeze(0),
            }

            for loss in self.losses:
                det_loss = self.get_loss(
                    loss, outputs=outputs_i,
                    gt_instances=[gt_instances_i],
                    indices=[(matched_indices[:, 0], matched_indices[:, 1])],
                )
                self.losses_dict.update({
                    f'frame_{self._current_frame_idx}_det_{key}_{dec_lvl}': value
                    for key, value in det_loss.items()
                })

        return detection_instances