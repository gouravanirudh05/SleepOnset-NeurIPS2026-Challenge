"""Cache frozen REVE features for the exported windows.

Writes ``<arrays>/reve_{split}.npy`` with float16 features (N, C, P, D): per
channel, per 1-s patch, the 512-d REVE token — so any pooling can be tried
later without re-running the encoder. Uses the same preprocessing as the
submission (resample to 200 Hz, per-window z-score, clamp ±15).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from braindecode.models import REVE

arrays = Path(sys.argv[1])
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
meta = json.loads((arrays / "meta.json").read_text())
n_times = round(meta["n_times"] * 200 / meta["sfreq"])
device = "cuda" if torch.cuda.is_available() else "cpu"
model = REVE.from_pretrained(
    "brain-bzh/reve-base", n_outputs=1, n_chans=meta["n_chans"],
    n_times=n_times, sfreq=200, chs_info=None).to(device).eval()
names = [n.split("-", 1)[0] for n in meta["ch_names"]]
model.default_pos = model.get_positions(names)

for split in ("test", "val", "train"):
    out = arrays / f"reve_{split}.npy"
    if out.exists():
        continue
    X = np.load(arrays / f"{split}.npz")["X"]
    feats, t0 = [], time.time()
    for i in range(0, len(X), 64):
        xb = torch.from_numpy(X[i:i + 64]).to(device)
        xb = F.interpolate(xb, size=n_times, mode="linear", align_corners=False)
        m = xb.mean(-1, keepdim=True)
        s = xb.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        xb = ((xb - m) / s).clamp(-15, 15)
        with torch.inference_mode():
            f = model(xb, return_features=True)
        f = f["features"] if isinstance(f, dict) else f
        feats.append(f.half().cpu().numpy())
        if i % 1280 == 0:
            print(split, i, len(X), tuple(f.shape), f"{time.time()-t0:.0f}s",
                  flush=True)
    np.save(out, np.concatenate(feats))
    print("saved", out, f"{time.time()-t0:.0f}s", flush=True)
