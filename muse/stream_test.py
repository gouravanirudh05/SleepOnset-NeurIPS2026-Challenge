"""Stream a packaged submission over the test recordings like the official evaluation.

One window per ``predict`` call, in recording order, on a ``copy.deepcopy`` of
the model whose ``reset_state()`` runs first. Prints W-bMAE (per-recording,
averaged) and saves the predictions.

    python muse/stream_test.py --sub ../submissions/<name> [--recs 12] [--save preds.npy]
"""

import argparse
import copy
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch

from mlib import OFFICIAL, load, meta, score

sys.path.insert(0, str(OFFICIAL))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", type=Path, required=True)
    ap.add_argument("--recs", type=int, default=0, help="first N test recordings (0 = all)")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    spec = importlib.util.spec_from_file_location("sub_under_test", args.sub / "submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = meta()
    info = {"sfreq": float(m["sfreq"]), "ch_names": list(m["ch_names"]), "device": "cpu",
            "submission_dir": args.sub}
    model = mod.Solver.load_model(None, info)
    d = load("test")
    T = int(m["n_times"])
    n_rec = len(d["rec_n"]) if args.recs <= 0 else args.recs
    y, pred, rec = [], [], []
    t0, a = time.time(), 0
    for i in range(n_rec):
        o, n = int(d["rec_off"][i]), int(d["rec_n"][i])
        s = copy.deepcopy(model)
        s.reset_state()
        for k in range(n):
            x = torch.as_tensor(d["sig"][None, :, o + k * T:o + (k + 1) * T])
            pred.append(float(np.asarray(s.predict(x)).reshape(-1)[0]))
        y.append(np.minimum(d["y"][a:a + n], 600.0)); rec.append(np.full(n, i))
        a += n
    y, pred, rec = np.concatenate(y), np.array(pred), np.concatenate(rec)
    print(f"{n_rec} recordings, {len(y)} windows: W-bMAE {score(y, pred, rec)[0]:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    if args.save:
        np.save(args.save, pred)


if __name__ == "__main__":
    main()
