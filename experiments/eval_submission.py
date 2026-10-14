"""Score a packaged submission folder on the exported Sleep-EDF arrays.

    python eval_submission.py <submission_dir> [--split test] [--device cpu]
        [--ch-names TP9 AF7 AF8 TP10]

Loads ``submission.py`` exactly as Codabench does (``Solver().load_model``
then ``predict`` on batches) and reports bMAE, W-bMAE and per-bin MAE.
``--ch-names`` overrides the montage name in ``meta`` (to exercise the
decoding switch); the signals are unchanged.
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import sleepkit as sk  # noqa: E402

ARRAYS = HERE.parents[1] / "data/arrays"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ch-names", nargs="*")
    ap.add_argument("--save", type=Path)
    args = ap.parse_args()
    meta = json.loads((ARRAYS / "meta.json").read_text())
    if args.ch_names:
        meta["ch_names"] = args.ch_names
    meta.update(submission_dir=args.folder.resolve(), device=args.device,
                n_outputs=1, chs_info=None)
    spec = importlib.util.spec_from_file_location("submission", args.folder / "submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.set_num_threads(16)
    t0 = time.time()
    model = mod.Solver.__new__(mod.Solver).load_model(meta)
    d = np.load(ARRAYS / f"{args.split}.npz")
    X, y = d["X"], d["y"].astype(np.float64)
    pred = np.concatenate([np.asarray(model.predict(torch.as_tensor(X[i:i + 256])))
                           for i in range(0, len(X), 256)])
    print(f"{args.folder.name} [{args.split}] decode={getattr(model, 'decode', '?')} "
          f"bMAE {sk.bmae(y, pred):.2f}  W-bMAE {sk.bmae(y, pred, sk.SEVERITY):.2f}  "
          f"MAE {np.abs(pred - y).mean():.2f}  per-bin {sk.per_bin(y, pred)}  "
          f"({time.time() - t0:.0f}s)")
    if args.save:
        np.save(args.save, pred)


if __name__ == "__main__":
    main()
