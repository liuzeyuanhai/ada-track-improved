"""
Model build + forward-pass verification for DCFL+ADA-Track integration.
Run inside Docker: python tools/verify_model.py
"""
import argparse
import os
import sys
import torch
import numpy as np

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmcv import Config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='Path to config file')
    parser.add_argument('--work-dir', default='./work_dirs/verify_model')
    parser.add_argument('--no-full-forward', action='store_true',
                        help='Skip full forward pass (only build model + test components)')
    parser.add_argument('--cfg-options', nargs='+', default=[],
                        help='Override config options, e.g. data_root=/path/to/data')
    return parser.parse_args()


def green(s):
    return f'\033[92m{s}\033[0m'


def red(s):
    return f'\033[91m{s}\033[0m'


def check(msg, condition):
    if condition:
        print(f'  {green("[PASS]")} {msg}')
    else:
        print(f'  {red("[FAIL]")} {msg}')
    return condition


def test_model_build(cfg):
    """Step 1: Build model from config and verify structure."""
    print('\n' + '=' * 70)
    print('STEP 1: Model Build & Structure Verification')
    print('=' * 70)

    # Import plugin modules (required before model build)
    import importlib
    if cfg.get('plugin', False):
        plugin_dir = cfg.get('plugin_dir', 'plugin/track/')
        if plugin_dir.endswith('/'):
            plugin_dir = plugin_dir[:-1]
        plugin_module = plugin_dir.replace('/', '.')
        for mod in ['models.trackers.tracker', 'models.dense_heads.detr3d_head',
                     'models.losses.gjsd_loss', 'models.losses.parallel_matcher']:
            importlib.import_module(f'{plugin_module}.{mod}')
        print(f'  Loaded plugin from: {plugin_module}')

    from mmdet3d.models import build_detector
    model = build_detector(cfg.model)
    print(f'  Model type: {type(model).__name__}')
    all_ok = True

    # Check detector head
    head = model.pts_bbox_head
    head_type = type(head).__name__
    print(f'  Head type: {head_type}')
    all_ok &= check('Head is MaskedDETR3DAssoTrackingHead',
                    'MaskedDETR3DAssoTrackingHead' in head_type)

    # Check Gaussian branches exist
    has_gaussian = hasattr(head, 'gaussian_branches')
    all_ok &= check('Gaussian branches exist', has_gaussian)
    if has_gaussian:
        nb = len(head.gaussian_branches)
        all_ok &= check(f'  {nb} gaussian branches (expected 6)', nb == 6)
        # Check structure: last layer should output 5 values
        last_layer = head.gaussian_branches[0][-1]
        out_features = last_layer.out_features
        all_ok &= check(f'  Gaussian output dim = {out_features} (expected 5)', out_features == 5)

    # Check GJSD loss exists
    has_gjsd = hasattr(model, 'gjsd_loss')
    all_ok &= check('GJSD loss module exists', has_gjsd)
    if has_gjsd:
        all_ok &= check(f'  GJSD loss_weight = {model.gjsd_loss.loss_weight} (expected 2.0)',
                        abs(model.gjsd_loss.loss_weight - 2.0) < 0.01)
        all_ok &= check(f'  GJSD sigma_reg_weight = {model.gjsd_loss.sigma_reg_weight} (expected 0.1)',
                        abs(model.gjsd_loss.sigma_reg_weight - 0.1) < 0.01)

    # Check C2F config
    all_ok &= check(f'C2F enabled: {model.c2f_enabled}', model.c2f_enabled is True)
    all_ok &= check(f'C2F topk = {model.c2f_topk} (expected 16)', model.c2f_topk == 16)
    all_ok &= check(f'C2F topq = {model.c2f_topq} (expected 12)', model.c2f_topq == 12)
    all_ok &= check(f'C2F gauss_thr = {model.c2f_gauss_thr} (expected 0.6)',
                    abs(model.c2f_gauss_thr - 0.6) < 0.01)

    # Check criterion has C2F method
    criterion = model.criterion
    has_c2f = hasattr(criterion, 'match_for_detection_queries_c2f')
    all_ok &= check('C2F matching method exists on criterion', has_c2f)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  Trainable parameters: {n_params / 1e6:.2f}M')

    return model, all_ok


def test_gaussian_branch_forward(head, device='cpu'):
    """Step 2: Test Gaussian branch forward pass with random features."""
    print('\n' + '=' * 70)
    print('STEP 2: Gaussian Branch Forward Pass')
    print('=' * 70)

    B, N, D = 1, 300, 256
    x = torch.randn(B, N, D, device=device)
    all_ok = True

    for lvl in range(len(head.gaussian_branches)):
        out = head.gaussian_branches[lvl](x)
        ok = out.shape == (B, N, 5)
        all_ok &= check(f'Layer {lvl}: output shape {tuple(out.shape)}', ok)
        if ok:
            mu_x, mu_y, log_sx, log_sy, rho = out[0, 0]
            sx = log_sx.exp()
            sy = log_sy.exp()
            all_ok &= check(f'  sigma_x > 0: {sx.item():.4f}', sx.item() > 0)
            all_ok &= check(f'  sigma_y > 0: {sy.item():.4f}', sy.item() > 0)
            all_ok &= check(f'  rho in [-1,1]: {rho.item():.4f}', -1.0 <= rho.item() <= 1.0)

    return all_ok


def test_gjsd_loss(head, device='cpu'):
    """Step 3: Test GJSD loss computation."""
    print('\n' + '=' * 70)
    print('STEP 3: GJSD Loss Computation')
    print('=' * 70)

    from dcfl_core.gaussian_utils import xy_wh_r_2_xy_sigma, get_gjsd

    # Create tiny box scenario: 2 predicted boxes vs 2 GT boxes
    # Format pred: (cx, cy, log(w), log(l), cz, log(h), sin, cos, vx, vy)
    pred_boxes = torch.tensor([
        [25.0, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 25.0, 0.0, 0.0, 2.5, 0.0, 0.0, 1.0, 0.0, 0.0],
    ], device=device, dtype=torch.float32)

    # Format GT: (cx, cy, w, l, cz, h, sin_theta, cos_theta, vx) -- 9 values
    target_boxes = torch.tensor([
        [25.5, 0.5, 1.0, 1.0, 2.5, 0.5, 0.0, 1.0, 0.0],
        [0.5, 24.5, 1.0, 1.0, 2.5, 0.5, 0.0, 1.0, 0.0],
    ], device=device, dtype=torch.float32)

    pred_gaussian = torch.tensor([
        [25.0, 0.0, -2.0, -2.0, 0.0],
        [0.0, 25.0, -2.0, -2.0, 0.0],
    ], device=device, dtype=torch.float32)

    from plugin.track.models.losses.gjsd_loss import GJSDLoss
    gjdloss_fn = GJSDLoss(loss_weight=2.0, sigma_reg_weight=0.1).to(device)
    losses = gjdloss_fn(pred_boxes, pred_gaussian, target_boxes)

    all_ok = True
    all_ok &= check('loss_gjsd present', 'loss_gjsd' in losses)
    all_ok &= check('loss_sigma_reg present', 'loss_sigma_reg' in losses)
    all_ok &= check(f'loss_gjsd: {losses["loss_gjsd"].item():.6f} (finite)',
                    torch.isfinite(losses['loss_gjsd']))
    all_ok &= check(f'loss_sigma_reg: {losses["loss_sigma_reg"].item():.6f} (finite)',
                    torch.isfinite(losses['loss_sigma_reg']))

    # Test empty input edge case
    empty_boxes = torch.zeros(0, 10, device=device)
    empty_gauss = torch.zeros(0, 5, device=device)
    empty_target = torch.zeros(0, 9, device=device)
    empty_losses = gjdloss_fn(empty_boxes, empty_gauss, empty_target)
    all_ok &= check(f'Empty input: loss_gjsd = {empty_losses["loss_gjsd"].item():.4f} (expected 0.0)',
                    abs(empty_losses['loss_gjsd'].item()) < 1e-6)
    all_ok &= check(f'Empty input: loss_sigma_reg = {empty_losses["loss_sigma_reg"].item():.4f} (expected 0.0)',
                    abs(empty_losses['loss_sigma_reg'].item()) < 1e-6)

    # Visual check: small offset should give small GJSD
    pred_close = torch.tensor([
        [25.1, 0.1, 0.0, 0.0, 2.5, 0.0, 0.0, 1.0, 0.0, 0.0],
    ], device=device, dtype=torch.float32)
    pred_close_gauss = torch.tensor([
        [25.1, 0.1, -2.0, -2.0, 0.0],
    ], device=device, dtype=torch.float32)
    tgt_close = torch.tensor([
        [25.0, 0.0, 1.0, 1.0, 2.5, 0.5, 0.0, 1.0, 0.0],
    ], device=device, dtype=torch.float32)
    close_losses = gjdloss_fn(pred_close, pred_close_gauss, tgt_close)
    print(f'  Close match GJSD: {close_losses["loss_gjsd"].item():.6f} (should be small)')

    # Far match: should give larger GJSD
    pred_far = torch.tensor([
        [50.0, 50.0, 0.0, 0.0, 2.5, 0.0, 0.0, 1.0, 0.0, 0.0],
    ], device=device, dtype=torch.float32)
    pred_far_gauss = torch.tensor([
        [50.0, 50.0, -2.0, -2.0, 0.0],
    ], device=device, dtype=torch.float32)
    tgt_far = torch.tensor([
        [0.0, 0.0, 1.0, 1.0, 2.5, 0.5, 0.0, 1.0, 0.0],
    ], device=device, dtype=torch.float32)
    far_losses = gjdloss_fn(pred_far, pred_far_gauss, tgt_far)
    print(f'  Far match GJSD:   {far_losses["loss_gjsd"].item():.6f} (should be larger)')
    all_ok &= check('Close < Far GJSD',
                    close_losses['loss_gjsd'] < far_losses['loss_gjsd'])

    return all_ok


def test_dummy_forward(model, cfg, device='cpu'):
    """Step 4: Full forward pass with dummy data."""
    print('\n' + '=' * 70)
    print('STEP 4: Full Forward Pass (Dummy Data)')
    print('=' * 70)

    B, N_cam, C, H, W = 1, 1, 3, 384, 640
    all_ok = True

    # Create img_metas with realistic structure
    img_metas = [{
        'img_shape': [(H, W, 3)],
        'input_shape': [(H, W)],
        'lidar2img': {
            'extrinsic': np.eye(4, dtype=np.float32),
            'intrinsic': np.array([[600, 0, W/2], [0, 600, H/2], [0, 0, 1]], dtype=np.float32),
        },
        'ori_shape': [(H, W, 3)],
        'filename': ['/tmp/dummy.png'],
        'box_mode_3d': 0,
        'scene_token': 'dummy_scene',
        'sample_idx': 0,
    }]

    try:
        # Run forward_train with dummy data
        img = torch.randn(B, N_cam, C, H, W, device=device)
        gt_bboxes_3d = [torch.randn(3, 9, device=device)]
        gt_labels_3d = [torch.zeros(3, dtype=torch.long, device=device)]
        instance_inds = [torch.tensor([0, 1, 2], device=device)]
        l2g_r_mat = [np.eye(3, dtype=np.float32)]
        l2g_t = [np.zeros(3, dtype=np.float32)]
        timestamp = [0.0]

        model = model.to(device)
        model.train()

        with torch.no_grad():
            loss_dict = model.forward_train(
                points=None,
                img=img,
                radar=None,
                img_metas=img_metas,
                gt_bboxes_3d=gt_bboxes_3d,
                gt_labels_3d=gt_labels_3d,
                instance_inds=instance_inds,
                l2g_r_mat=l2g_r_mat,
                l2g_t=l2g_t,
                timestamp=timestamp,
            )

        print(f'  Loss keys ({len(loss_dict)}): {list(loss_dict.keys())[:10]}...')
        for k, v in list(loss_dict.items())[:8]:
            print(f'    {k}: {v.item():.4f}')

        # Check for GJSD-specific loss keys
        gjsd_keys = [k for k in loss_dict if 'gjsd' in k.lower()]
        sigma_keys = [k for k in loss_dict if 'sigma' in k.lower()]
        print(f'\n  GJSD loss keys found: {gjsd_keys}')
        print(f'  Sigma reg keys found: {sigma_keys}')
        all_ok &= check('GJSD loss computed in forward', len(gjsd_keys) > 0)
        all_ok &= check('Sigma reg computed in forward', len(sigma_keys) > 0)
        all_ok &= check('All losses finite',
                        all(torch.isfinite(v).item() for v in loss_dict.values()))

    except Exception as e:
        print(red(f'\n  Forward pass failed: {e}'))
        import traceback
        traceback.print_exc()
        all_ok = False

    return all_ok


def main():
    args = parse_args()

    print('=' * 70)
    print('  DCFL+ADA-Track Integration Verification')
    print('=' * 70)

    # Load config
    cfg = Config.fromfile(args.config)
    for opt in args.cfg_options:
        k, v = opt.split('=', 1)
        try:
            v = eval(v)
        except:
            pass
        cfg.merge_from_dict({k: v})

    os.makedirs(args.work_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'\nDevice: {device}\n')

    results = {}

    # Step 1: Build model
    model, ok = test_model_build(cfg)
    results['Model Build'] = ok
    if not ok:
        print(red('\nModel build failed, skipping remaining tests.'))
        sys.exit(1)

    head = model.pts_bbox_head.to(device)

    # Step 2: Gaussian branch forward
    results['Gaussian Branch'] = test_gaussian_branch_forward(head, device)

    # Step 3: GJSD loss
    results['GJSD Loss'] = test_gjsd_loss(head, device)

    # Step 4: Full forward (optional)
    if not args.no_full_forward:
        results['Full Forward'] = test_dummy_forward(model, cfg, device)
    else:
        print('\n  Skipping full forward pass (--no-full-forward).')

    # Summary
    print('\n' + '=' * 70)
    print('  RESULTS SUMMARY')
    print('=' * 70)
    for name, ok in results.items():
        status = green('PASS') if ok else red('FAIL')
        print(f'  {status}  {name}')

    all_pass = all(results.values())
    print(f'\n  {"ALL CHECKS PASSED" if all_pass else "SOME CHECKS FAILED"}')
    return 0 if all_pass else 1


if __name__ == '__main__':
    sys.exit(main())
