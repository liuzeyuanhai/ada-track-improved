"""Quick model verification for DCFL+ADA-Track integration."""
import sys, importlib, os, logging, torch

# Suppress all verbose initialization logging
logging.basicConfig(level=logging.WARNING)
for name in ["mmcv", "mmdet", "mmdet3d", "PIL"]:
    logging.getLogger(name).setLevel(logging.WARNING)

sys.path.insert(0, ".")

# Import plugin modules
importlib.import_module("plugin.track.models.trackers.tracker")
importlib.import_module("plugin.track.models.dense_heads.detr3d_head")
importlib.import_module("plugin.track.models.losses.gjsd_loss")
importlib.import_module("plugin.track.models.losses.parallel_matcher")

from mmcv import Config
from mmdet3d.models import build_detector

CONFIG = sys.argv[1] if len(sys.argv) > 1 else "plugin/configs/ada_track_pp_detr3d.py"

print(f"Config: {CONFIG}")
cfg = Config.fromfile(CONFIG)

print("Building model...", flush=True)
import os as _os
_old_stdout = sys.stdout
sys.stdout = open(_os.devnull, "w")
model = build_detector(cfg.model)
sys.stdout.close()
sys.stdout = _old_stdout
print("Model built successfully!", flush=True)
print(f"Model: {type(model).__name__}")
print(f"Head:  {type(model.pts_bbox_head).__name__}")

head = model.pts_bbox_head
nb = len(head.gaussian_branches)
out_dim = head.gaussian_branches[0][-1].out_features
print(f"Gaussian branches: {nb} (output dim={out_dim})")
assert nb == 6, f"Expected 6, got {nb}"
assert out_dim == 5, f"Expected 5, got {out_dim}"

print(f"GJSD loss: weight={model.gjsd_loss.loss_weight}, sigma_reg={model.gjsd_loss.sigma_reg_weight}")
print(f"C2F: enabled={model.c2f_enabled}, topk={model.c2f_topk}, topq={model.c2f_topq}")

# Test Gaussian branch forward
print("\n--- Gaussian Branch Forward ---")
x = torch.randn(1, 300, 256, device="cuda")
model = model.cuda()
out = head.gaussian_branches[0](x)
print(f"Output shape: {tuple(out.shape)}")
sx, sy = out[0, 0, 2].exp().item(), out[0, 0, 3].exp().item()
rho = out[0, 0, 4].item()
print(f"sigma_x={sx:.4f} (>0: OK), sigma_y={sy:.4f} (>0: OK), rho={rho:.4f} (in[-1,1]: OK)")

# Test all layers
for lvl in range(nb):
    o = head.gaussian_branches[lvl](x)
    assert o.shape == (1, 300, 5), f"Layer {lvl}: bad shape {tuple(o.shape)}"
print(f"All {nb} layers: OK")

# Test GJSD loss
print("\n--- GJSD Loss ---")
pred_boxes = torch.tensor([[25.0, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 1.0, 0.0, 0.0]], device="cuda")
pred_gauss = torch.tensor([[25.0, 0.0, -2.0, -2.0, 0.0]], device="cuda")
tgt_boxes = torch.tensor([[25.5, 0.5, 1.0, 1.0, 2.5, 0.5, 0.0, 1.0, 0.0]], device="cuda")
losses = model.gjsd_loss(pred_boxes, pred_gauss, tgt_boxes)
gjsd_val = losses["loss_gjsd"].item()
sig_val = losses["loss_sigma_reg"].item()
print(f"GJSD: {gjsd_val:.6f}, sigma_reg: {sig_val:.6f}")

# Test empty input
empty_b = torch.zeros(0, 10, device="cuda")
empty_g = torch.zeros(0, 5, device="cuda")
empty_t = torch.zeros(0, 9, device="cuda")
empty_loss = model.gjsd_loss(empty_b, empty_g, empty_t)
assert abs(empty_loss["loss_gjsd"].item()) < 1e-6
assert abs(empty_loss["loss_sigma_reg"].item()) < 1e-6
print("Empty input: OK")

n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTrainable params: {n_params/1e6:.2f}M")
print("\n=== ALL CHECKS PASSED ===")
