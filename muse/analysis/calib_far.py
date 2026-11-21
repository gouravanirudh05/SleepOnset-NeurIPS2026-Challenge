"""Two-fold check of a post-hoc lift of far predictions (saved stress_stream runs).

    p' = p + a * max(p - T, 0)          (stretch predictions above T)

(a, T) is chosen on one half of the recordings and scored on the other half,
then the halves swap. Prints the held-out W-bMAE against the raw predictions.

    python muse/analysis/calib_far.py <run_0.npz> <run_20.npz>
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlib import score  # noqa: E402

A = np.round(np.arange(0.0, 2.01, 0.1), 2)
T = [30, 60, 90, 120, 150, 200, 250, 300]


def lift(p, a, t):
    return np.clip(p + a * np.maximum(p - t, 0.0), 0.0, 600.0)


def fit(y, p, r):
    best = (score(y, p, r)[0], 0.0, T[0])
    for t in T:
        for a in A[1:]:
            w = score(y, lift(p, a, t), r)[0]
            if w < best[0]:
                best = (w, a, t)
    return best


def main():
    runs = [np.load(f) for f in sys.argv[1:3]]
    halves = [(d["y"], d["p"], d["rec"]) for d in runs]
    tot_raw = tot_cal = 0.0
    for i, (tr, te) in enumerate([(0, 1), (1, 0)]):
        w_tr, a, t = fit(*halves[tr])
        y, p, r = halves[te]
        raw, cal = score(y, p, r)[0], score(y, lift(p, a, t), r)[0]
        tot_raw += raw / 2
        tot_cal += cal / 2
        print(f"fit on half {tr}: a={a} T={t} (train {w_tr:.2f}) -> held-out half {te}: raw {raw:.2f}, lifted {cal:.2f}")
    print(f"mean held-out: raw {tot_raw:.2f}, lifted {tot_cal:.2f}")
    y = np.concatenate([h[0] for h in halves])
    p = np.concatenate([h[1] for h in halves])
    r = np.concatenate([h[2] + 1000 * j for j, h in enumerate(halves)])
    w, a, t = fit(y, p, r)
    print(f"fit on all 40: a={a} T={t}: {score(y, p, r)[0]:.2f} -> {w:.2f}")


if __name__ == "__main__":
    main()
