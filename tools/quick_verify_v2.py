"""Quick model verification with progress file for Docker visibility."""
import sys, importlib, os, logging, torch

# Progress helper: writes to file AND stderr (unbuffered)
PROGRESS_FILE = "/workspace/verify_progress.txt"

def progress(msg):
    with open(PROGRESS_FILE, "a") as f:
        f.write(msg + "\n")
        f.flush()
    print(msg, flush=True)

# Clear progress file
with open(PROGRESS_FILE, "w") as f:
    f.write("")

progress("=== Quick Verify v2 (step-by-step) ===")

logging.basicConfig(level=logging.WARNING)
for name in ["mmcv", "mmdet", "mmdet3d", "PIL"]:
    logging.getLogger(name).setLevel(logging.WARNING)

sys.path.insert(0, ".")

progress("Step 0/4: Importing modules...")
importlib.import_module("plugin.track.models.trackers.tracker")
importlib.import_module("plugin.track.models.dense_heads.detr3d_head")
importlib.import_module("plugin.track.models.losses.gjsd_loss")
importlib.import_module("plugin.track.models.losses.parallel_matcher")
progress("Step 0/4: Done (imports OK)")

from mmcv import Config
from mmdet3d.models import build_detector

CONFIG = sys.argv[1] if len(sys.argv) > 1 else "plugin/configs/ada_track_pp_detr3d.py"
progress(f"Config: {CONFIG}")
cfg = Config.fromfile(CONFIG)

progress("Step 1/4: Building model (this may take 1-2 min)...")
import os as _os
_old_stdout = sys.stdout
sys.stdout = open(_os.devnull, "w")
model = build_detector(cfg.model)
sys.stdout.close()
sys.stdout = _old_stdout
progress("Step 1/4: Model built OK")
progress(f"  Model: {type(model).__name__}")
progress(f"  Head:  {type(model.pts_bbox_head).__name__}")

head = model.pts_bbox_head
nb = len(head.gaussian_branches)
out_dim = head.gaussian_branches[0][-1].out_features
progress(f"  Gaussian branches: {nb} (output dim={out_dim})")
assert nb == 6, f"Expected 6, got {nb}"
assert out_dim == 5, f"Expected 5, got {out_dim}"
progress(f"  GJSD loss: weight={model.gjsd_loss.loss_weight}, sigma_reg={model.gjsd_loss.sigma_reg_weight}")
progress(f"  C2F: enabled={model.c2f_enabled}, topk={model.c2f_topk}, topq={model.c2f_topq}")

progress("Step 2/4: Moving model to GPU...")
sys.stdout = open(os.devnull, "w")
model = model.cuda()
sys.stdout.close()
sys.stdout = sys.__stdout__
progress("Step 2/4: Model on GPU OK")

progress("Step 3/4: Gaussian Branch forward...")
x = torch.randn(1, 300, 256, device="cuda")
out = head.gaussian_branches[0](x)
progress(f"  Output shape: {tuple(out.shape)}")
sx, sy = out[0, 0, 2].exp().item(), out[0, 0, 3].exp().item()
rho = out[0, 0, 4].item()
progress(f"  sigma_x={sx:.4f}, sigma_y={sy:.4f}, rho={rho:.4f}")

for lvl in range(nb):
    o = head.gaussian_branches[lvl](x)
    assert o.shape == (1, 300, 5), f"Layer {lvl}: bad shape {tuple(o.shape)}"
progress(f"  All {nb} layers: OK")

progress("Step 3/4: GJSD Loss...")
pred_boxes = torch.tensor([[25.0, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 1.0, 0.0, 0.0]], device="cuda")
pred_gauss = torch.tensor([[25.0, 0.0, -2.0, -2.0, 0.0]], device="cuda")
tgt_boxes = torch.tensor([[25.5, 0.5, 1.0, 1.0, 2.5, 0.5, 0.0, 1.0, 0.0]], device="cuda")
losses = model.gjsd_loss(pred_boxes, pred_gauss, tgt_boxes)
progress(f"  GJSD: {losses['loss_gjsd'].item():.6f}, sigma_reg: {losses['loss_sigma_reg'].item():.6f}")

empty_b = torch.zeros(0, 10, device="cuda")
empty_g = torch.zeros(0, 5, device="cuda")
empty_t = torch.zeros(0, 9, device="cuda")
empty_loss = model.gjsd_loss(empty_b, empty_g, empty_t)
assert abs(empty_loss["loss_gjsd"].item()) < 1e-6
assert abs(empty_loss["loss_sigma_reg"].item()) < 1e-6
progress("  Empty input: OK")

n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
progress(f"Step 4/4: Trainable params: {n_params/1e6:.2f}M")
progress("=== ALL CHECKS PASSED ===")
