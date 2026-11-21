"""Stream a packaged submission over distorted test recordings (sealed-shift probe).

Sealed scores of shipped builds jumped (sd17 ~32 -> 230, r5 ~30 -> 95) once the
private cohort changed. This replays a build on the 40 public test recordings
after one distortion, to see which shift reproduces that pattern:

  none        as streamed in warm-up
  crop<M>     keep only the last M minutes before N2 (start cut: no device transient)
  skip<M>     drop the first M minutes of every recording (recordings shorter than that vanish)
  rand<a>-<b> drop a random a..b minutes per recording (seeded; cut off the 30-s grid in general)
  prepend<M>  M minutes of another recording's start (with its device transient)
              before this recording: longer time to N2 than in training
  scale<f>    multiply the signal by f (units / gain change)

    python muse/analysis/stress_stream.py --sub <dir> --shift crop5 [--recs 20] [--threads 4]
"""

import argparse
import copy
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch

MUSE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MUSE))
from mlib import OFFICIAL, load, meta, score  # noqa: E402

sys.path.insert(0, str(OFFICIAL))


def recordings(shift, n_rec):
    d = load("test")
    T = int(meta()["n_times"])
    off, ns = d["rec_off"], d["rec_n"]
    starts = np.r_[0, np.cumsum(ns)]
    for i in range(n_rec):
        o, n = int(off[i]), int(ns[i])
        W = d["sig"][:, o:o + n * T].reshape(4, n, T).transpose(1, 0, 2)
        y = d["y"][starts[i]:starts[i] + n].astype(float)
        if shift.startswith("crop"):
            m = int(float(shift[4:]) * 12)
            if n > m:
                W, y = W[-m:], y[-m:]
        elif shift.startswith("skip"):        # first M minutes never delivered (sealed Nov 16 update)
            m = int(float(shift[4:]) * 12)
            if n - m < 6:                       # nothing (or almost nothing) left before N2
                continue
            W, y = W[m:], y[m:]
        elif shift.startswith("rand"):        # rand<lo>-<hi>: drop a random lo..hi minutes (per recording, seeded)
            lo, hi = (int(float(v) * 12) for v in shift[4:].split("-"))
            m = int(np.random.default_rng(1000 + i).integers(lo, hi + 1))
            if n - m < 6:
                continue
            W, y = W[m:], y[m:]
        elif shift.startswith("prepend"):
            p = int(float(shift[7:]) * 12)
            j = (i + 1) % len(ns)
            oj, nj = int(off[j]), int(ns[j])
            p = min(p, nj)
            P = d["sig"][:, oj:oj + p * T].reshape(4, p, T).transpose(1, 0, 2)
            W = np.concatenate([P, W])
            y = np.r_[y[0] + WIN * np.arange(p, 0, -1), y]
        elif shift.startswith("scale"):
            W = W * float(shift[5:])
        elif shift != "none":
            raise ValueError(shift)
        yield W.astype(np.float32), np.minimum(y, 600.0)


WIN = 5.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", type=Path, required=True)
    ap.add_argument("--shift", default="none")
    ap.add_argument("--recs", type=int, default=40)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--first", type=int, default=0, help="skip the first N recordings")
    ap.add_argument("--save", type=Path, help="write per-window y, p, rec to this .npz")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    spec = importlib.util.spec_from_file_location("sub_under_test", args.sub / "submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = meta()
    info = {"sfreq": float(m["sfreq"]), "ch_names": list(m["ch_names"]), "device": "cpu",
            "submission_dir": args.sub}
    model = mod.Solver.load_model(None, info)
    t0 = time.time()
    ys, ps, rs = [], [], []
    for i, (W, y) in enumerate(recordings(args.shift, args.recs)):
        if i < args.first:
            continue
        s = copy.deepcopy(model)
        s.reset_state()
        ps += [float(np.asarray(s.predict(torch.as_tensor(w[None]))).reshape(-1)[0]) for w in W]
        ys.append(y)
        rs.append(np.full(len(y), i))
    y, p, r = np.concatenate(ys), np.array(ps), np.concatenate(rs)
    if args.save:
        np.savez(args.save, y=y, p=p, rec=r)
    w, *_ = score(y, p, r)
    bins = np.digitize(y, [40, 90, 300])
    mae = " ".join(f"{np.abs(p - y)[bins == b].mean():.0f}" for b in range(4))
    print(f"{args.sub.name:<28} {args.shift:<10} W-bMAE {w:7.2f}  bin MAE [0-40,40-90,90-300,300+] {mae}  "
          f"mean pred {p.mean():.0f} vs true {y.mean():.0f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
