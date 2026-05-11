"""Minimal GPU test — isolate the hang."""
import sys, os, importlib, logging, torch

logging.basicConfig(level=logging.WARNING)
for name in ["mmcv", "mmdet", "mmdet3d", "PIL"]:
    logging.getLogger(name).setLevel(logging.WARNING)

sys.path.insert(0, ".")

print("1. Imports...", flush=True)
importlib.import_module("plugin.track.models.trackers.tracker")
importlib.import_module("plugin.track.models.dense_heads.detr3d_head")
importlib.import_module("plugin.track.models.losses.gjsd_loss")
importlib.import_module("plugin.track.models.losses.parallel_matcher")
print("   Done", flush=True)

from mmcv import Config
from mmdet3d.models import build_detector

cfg = Config.fromfile("plugin/configs/ada_track_pp_detr3d.py")
print("2. Config loaded", flush=True)

print("3. Building model (stdout suppressed)...", flush=True)
f = open(os.devnull, "w")
old = sys.stdout
sys.stdout = f
model = build_detector(cfg.model)
sys.stdout = old
f.close()
print(f"   Done: {type(model).__name__}", flush=True)

# Check device before moving
print(f"4. Current device of first param: {next(model.parameters()).device}", flush=True)

# Try just .to() instead of .cuda()
print("5. Moving to GPU (stdout suppressed)...", flush=True)
f = open(os.devnull, "w")
old = sys.stdout
sys.stdout = f
try:
    model = model.cuda()
    print("   RESTORED: Done!", flush=True)
except Exception as e:
    print(f"   RESTORED: ERROR: {e}", flush=True)
sys.stdout = old
f.close()

print(f"   Device now: {next(model.parameters()).device}", flush=True)
print("6. Creating test tensor...", flush=True)
x = torch.randn(1, 300, 256, device="cuda")
print(f"   Done: {x.shape}", flush=True)

print("7. Testing Gaussian branch...", flush=True)
out = model.pts_bbox_head.gaussian_branches[0](x)
print(f"   Output: {tuple(out.shape)}", flush=True)

print("ALL OK", flush=True)
