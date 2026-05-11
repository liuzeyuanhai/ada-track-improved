"""CPU-only model verification — no GPU needed."""
import sys, os, importlib, logging, torch

logging.basicConfig(level=logging.WARNING)
for name in ["mmcv", "mmdet", "mmdet3d", "PIL"]:
    logging.getLogger(name).setLevel(logging.WARNING)

sys.path.insert(0, ".")

print("0. Imports...", flush=True)
importlib.import_module("plugin.track.models.trackers.tracker")
importlib.import_module("plugin.track.models.dense_heads.detr3d_head")
importlib.import_module("plugin.track.models.losses.gjsd_loss")
importlib.import_module("plugin.track.models.losses.parallel_matcher")
print("   OK", flush=True)

from mmcv import Config
from mmdet3d.models import build_detector

cfg = Config.fromfile("plugin/configs/ada_track_pp_detr3d.py")
print("1. Config loaded", flush=True)

print("2. Building model (this takes ~2 min, all stdout suppressed)...", flush=True)
f = open(os.devnull, "w")
old = sys.stdout
sys.stdout = f
model = build_detector(cfg.model)
sys.stdout = old
f.close()
print(f"   OK: {type(model).__name__}", flush=True)

n = sum(p.numel() for p in model.parameters())
print(f"   Total params: {n/1e6:.1f}M", flush=True)

head = model.pts_bbox_head
print(f"3. Head: {type(head).__name__}", flush=True)
print(f"   Gaussian branches: {len(head.gaussian_branches)}, dim={head.gaussian_branches[0][-1].out_features}", flush=True)

# CPU forward test
print("4. Gaussian forward (CPU)...", flush=True)
x = torch.randn(1, 300, 256)
for lvl, branch in enumerate(head.gaussian_branches):
    o = branch(x)
    assert o.shape == (1, 300, 5), f"Layer {lvl}: shape {tuple(o.shape)}"
    sx = o[0,0,2].exp().item()
    sy = o[0,0,3].exp().item()
    rho = o[0,0,4].item()
    assert sx > 0 and sy > 0, f"Layer {lvl}: sigma_x={sx}"
    assert -1 <= rho <= 1, f"Layer {lvl}: rho={rho}"
print(f"   All {len(head.gaussian_branches)} layers OK (sigma>0, rho in [-1,1])", flush=True)

# GJSD loss test (CPU)
print("5. GJSD loss (CPU)...", flush=True)
pred_b = torch.tensor([[25.0, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 1.0, 0.0, 0.0]])
pred_g = torch.tensor([[25.0, 0.0, -2.0, -2.0, 0.0]])
tgt_b = torch.tensor([[25.5, 0.5, 1.0, 1.0, 2.5, 0.5, 0.0, 1.0, 0.0]])
losses = model.gjsd_loss(pred_b, pred_g, tgt_b)
print(f"   GJSD={losses['loss_gjsd'].item():.6f}, sigma_reg={losses['loss_sigma_reg'].item():.6f}", flush=True)

# Empty input
eb = torch.zeros(0, 10); eg = torch.zeros(0, 5); et = torch.zeros(0, 9)
el = model.gjsd_loss(eb, eg, et)
assert abs(el['loss_gjsd'].item()) < 1e-6 and abs(el['loss_sigma_reg'].item()) < 1e-6
print("   Empty input: OK", flush=True)

print(f"\n=== ALL PASSED (CPU) ===", flush=True)
print(f"Model has {n/1e6:.1f}M params. GPU test requires patience or bigger GPU.", flush=True)
