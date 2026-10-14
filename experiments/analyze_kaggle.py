"""Summarise Kaggle runs and search ensembles (weights chosen on val only).

    python analyze_kaggle.py <kaggle_out_dir> [<kaggle_out_dir> ...]

Writes RESULTS.md next to this script.
"""

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import sleepkit as sk

A = Path.home() / "Desktop/NeurIPS/data/arrays"
ytr, yva, yte = (np.load(A / f"{s}.npz")["y"] for s in ("train", "val", "test"))
dirs = [Path(d) for d in sys.argv[1:]]
VALUES = np.load(dirs[0] / "class_values.npy")
WB, WS = sk.metric_weights(ytr), sk.metric_weights(ytr, sk.SEVERITY)


def scores(pv, pt):
    return (sk.bmae(yva, sk.decode(pv, VALUES, WB)),
            sk.bmae(yte, sk.decode(pt, VALUES, WB)),
            sk.bmae(yte, sk.decode(pt, VALUES, WS), sk.SEVERITY))


rows, probs = [], defaultdict(list)
for d in dirs:
    for line in (d / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "error" in r:
            rows.append(f"| {r['tag']} | error: {r['error'][:60]} | | | |")
            continue
        cfg = r["tag"].rsplit("_s", 1)[0]
        pv = np.load(d / f"proba_{r['tag']}_val.npy")
        pt = np.load(d / f"proba_{r['tag']}_test.npy")
        probs[cfg].append((r, pv, pt))

# The local spectral LogReg (train-only fit) uses the same 18 classes.
spec_v = np.load(A / "proba_spec_LogReg_val.npy")
spec_t = np.load(A / "proba_spec_LogReg_test.npy")
assert spec_v.shape[1] == len(VALUES)

lines = ["| Config | Params | Seeds: test bMAE (mean ± sd) | Seed-ensemble val / test bMAE | Seed-ensemble test W-bMAE |",
         "|---|---|---|---|---|"]
ens = {"spec_logreg": (spec_v, spec_t)}
for cfg, runs in sorted(probs.items()):
    tb = np.array([r["test_bmae"] for r, _, _ in runs])
    pv = np.mean([p for _, p, _ in runs], 0)
    pt = np.mean([p for _, _, p in runs], 0)
    ens[cfg] = (pv, pt)
    v, t, w = scores(pv, pt)
    lines.append(f"| {cfg} | {runs[0][0]['params_M']:.2f}M | {tb.mean():.1f} ± {tb.std():.1f} (n={len(tb)}) "
                 f"| {v:.1f} / {t:.1f} | {w:.1f} |")
v, t, w = scores(spec_v, spec_t)
lines.append(f"| spectral LogReg (local) | <0.01M | — | {v:.1f} / {t:.1f} | {w:.1f} |")
lines += rows
lines += ["", "_`final_trainval*` rows were trained on train+val, so their val scores are "
          "in-sample (not comparable) and they are excluded from ensemble selection; "
          "only their test scores are meaningful._"]

# Greedy ensemble selection on val (Caruana et al. 2004), with replacement.
# Runs trained on train+val have in-sample val scores: never select on them.
names = [n for n in ens if "trainval" not in n]
chosen, best_v = [], 1e9
for _ in range(12):
    cand = []
    for n in names:
        pv = np.mean([ens[m][0] for m in chosen + [n]], 0)
        cand.append((sk.bmae(yva, sk.decode(pv, VALUES, WB)), n))
    v, n = min(cand)
    if v >= best_v - 1e-6:
        break
    best_v, chosen = v, chosen + [n]
pv = np.mean([ens[m][0] for m in chosen], 0)
pt = np.mean([ens[m][1] for m in chosen], 0)
v, t, w = scores(pv, pt)
lines += ["", f"**Greedy val-selected ensemble** ({', '.join(chosen)}): "
          f"val {v:.1f} | test bMAE {t:.1f} | test W-bMAE {w:.1f} | per-bin "
          f"{sk.per_bin(yte, sk.decode(pt, VALUES, WB))}"]

out = "\n".join(["# Results (Kaggle GPU runs + local spectral model)", ""] + lines)
(Path(__file__).parent / "RESULTS.md").write_text(out + "\n")
print(out)
