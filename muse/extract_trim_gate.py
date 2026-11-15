"""Recover ``trim_gate.npz`` from a packaged ``muse_ens.pt``.

The soft trim gate (logistic regression on the 16 first-window statistics of
``features.start_features``, fitted on train+val) ships inside the final
checkpoints but no script wrote it out; ``package_cells.py --trim`` needs it.

    python muse/extract_trim_gate.py --ckpt <unzipped submission>/muse_ens.pt --out ../data/muse_runs/trim_gate.npz
"""

import argparse
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if "trim" not in ck:
        raise SystemExit(f"{args.ckpt} has no trim gate")
    t = {k: np.asarray(v.numpy(), float) for k, v in ck["trim"].items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **t)
    print(f"wrote {args.out}: " + ", ".join(f"{k}{list(v.shape)}" for k, v in t.items()),
          f"lengths {t['lo']:.0f}-{t['hi']:.0f} windows")


if __name__ == "__main__":
    main()
