"""Boundary heads (``aux_bins``): do they help the main head, are they better bin classifiers than
the main posterior, and does fusing them into the posterior at decode time help?

    python muse/aux_analyse.py --cv ../data/muse_runs/r6
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlib  # noqa: E402
from features import start_features  # noqa: E402
from r6_analyse import boot, to_cells, trim_gate  # noqa: E402

THR = (40.0, 90.0, 300.0, 600.0)
V = mlib.CELL_VALUES
VB = mlib.bin_of(np.minimum(V, 600.0))


def implied_cum(P):
    """(n, 4) P(remaining < thr) implied by a cell posterior."""
    cdf = np.cumsum(P, 1)
    return np.stack([cdf[:, int(t / 5) - 1] for t in THR], 1)


def cum_to_bins(C):
    """Cumulative P(r < 40, 90, 300, 600) -> P(bin 0..3); bin 3 holds r >= 300 (capped)."""
    C = np.maximum.accumulate(np.clip(C, 1e-4, 1 - 1e-4), 1)
    return np.stack([C[:, 0], C[:, 1] - C[:, 0], C[:, 2] - C[:, 1], 1 - C[:, 2]], 1).clip(1e-6)


def fuse(P, C_aux, alpha):
    """Reweight each bin's mass of P by (aux bin prob / P's own bin prob) ** alpha."""
    if alpha == 0:
        return P
    pa, pi = cum_to_bins(C_aux), cum_to_bins(implied_cum(P))
    w = (pa / pi) ** alpha                       # (n, 4)
    Q = P * w[:, VB]
    return Q / Q.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", type=Path, required=True)
    args = ap.parse_args()
    res = {json.loads(l)["name"]: json.loads(l) for f in sorted(args.cv.rglob("cv_results.jsonl"))
           for l in f.read_text().splitlines()}
    files = {p.stem: p for p in args.cv.rglob("*.npy")}
    ds = [mlib.load("train"), mlib.load("val")]
    st = [mlib.structure(d) for d in ds]
    y = np.concatenate([d["y"] for d in ds]).astype(float)
    k = np.concatenate([s[1] for s in st]); r = np.concatenate([s[3] for s in st])
    rec = np.concatenate([s[0] + 100000 * i for i, s in enumerate(st)])
    subj_rec = np.concatenate([d["rec_subject"] for d in ds])
    dt = mlib.load("test"); rect, kt, _, rt = mlib.structure(dt); yt = dt["y"].astype(float)
    inv = np.unique(rec, return_inverse=True)[1]

    print("=== 1. multi-task effect on the main head (single groups, no gate; paired bootstrap) ===")
    pairs = [(a, "A_" + a.split("_", 1)[1]) for a in res if a.startswith("AUX")]
    for a, base in pairs:
        if base not in res:
            continue
        Pa, Pb = to_cells(np.load(files[f"oof_{a}"])), to_cells(np.load(files[f"oof_{base}"]))
        wa, _, pa = mlib.score(y, mlib.decode(Pa, k, V), rec)
        wb, _, pb = mlib.score(y, mlib.decode(Pb, k, V), rec)
        m, ci = boot(pb, pa, subj_rec)
        print(f"  {a:16s} OOF {wa:6.2f} vs {base:12s} {wb:6.2f}: delta {m:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]   "
              f"test {res[a]['test_wbmae']:.2f} vs {res[base]['test_wbmae']:.2f}")

    print("\n=== 2. bin discrimination: boundary heads vs the main posterior (AUC of P(r < thr)) ===")
    lab = np.stack([(r < t) for t in THR], 1).astype(int)
    aux_names = [a for a, _ in pairs if f"auxoof_{a}" in files]
    A_mean = np.mean([np.load(files[f"auxoof_{a}"]) for a in aux_names], 0)
    ens_groups = ["A_cls_reve", "A_cls_reve_dev", "A_lat_reve", "A_lat"]
    Pens = np.mean([to_cells(np.load(files[f"oof_{g}"])) for g in ens_groups], 0)
    rows = {"arm-A 4-group ensemble (implied)": implied_cum(Pens),
            "boundary heads, mean of AUX runs": A_mean}
    for a in aux_names:
        rows[f"{a} heads"] = np.load(files[f"auxoof_{a}"])
        rows[f"{a} main posterior (implied)"] = implied_cum(to_cells(np.load(files[f"oof_{a}"])))
    for nm, C in rows.items():
        print(f"  {nm:42s} " + "  ".join(f"<{int(t)}s {roc_auc_score(lab[:, j], C[:, j]):.3f}" for j, t in enumerate(THR)))

    print("\n=== 3. decode-time fusion into the arm-A ensemble (soft trim gate; alpha tuned on OOF) ===")
    fs = float(mlib.meta()["sfreq"])
    stv = np.concatenate([np.stack([start_features(d["sig"][:, o:o + 640], fs) for o in d["rec_off"]]) for d in ds])
    ste = np.stack([start_features(dt["sig"][:, o:o + 640], fs) for o in dt["rec_off"]])
    grid = np.concatenate([np.abs(s[3][np.cumsum(d["rec_n"]) - 1]) < 1e-3 for s, d in zip(st, ds)])
    q = np.zeros(len(grid))
    for tr, te in GroupKFold(5).split(stv, groups=subj_rec):
        mu, sd = stv[tr].mean(0), stv[tr].std(0) + 1e-6
        q[te] = 1 - LogisticRegression(C=0.1, max_iter=5000).fit((stv[tr] - mu) / sd, grid[tr]).predict_proba((stv[te] - mu) / sd)[:, 1]
    mu, sd = stv.mean(0), stv.std(0) + 1e-6
    qt = 1 - LogisticRegression(C=0.1, max_iter=5000).fit((stv - mu) / sd, grid).predict_proba((ste - mu) / sd)[:, 1]
    At = np.mean([np.load(files[f"auxtest_{a}"]) for a in aux_names], 0)
    for nm, groups in [("arm-A 4 groups", ens_groups),
                       ("4 groups, REVE groups swapped for their AUX twins",
                        [g for g in ens_groups if g not in ("A_cls_reve", "A_lat_reve")] + aux_names)]:
        P = trim_gate(np.mean([to_cells(np.load(files[f"oof_{g}"])) for g in groups], 0), k, q[inv])
        Pt = trim_gate(np.mean([to_cells(np.load(files[f"test_{g}"])) for g in groups], 0), kt, qt[rect])
        P /= P.sum(1, keepdims=True); Pt /= Pt.sum(1, keepdims=True)
        w0 = mlib.score(y, mlib.decode(P, k, V), rec)[0]
        wt0 = mlib.score(yt, mlib.decode(Pt, kt, V), rect)[0]
        print(f"  [{nm}] ({len(groups)} groups)")
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            Q, Qt = fuse(P, A_mean, alpha), fuse(Pt, At, alpha)
            w, _, per = mlib.score(y, mlib.decode(Q, k, V), rec)
            wt = mlib.score(yt, mlib.decode(Qt, kt, V), rect)[0]
            b = mlib.bin_of(y); p = mlib.decode(Q, k, V)
            mae = " ".join(f"{np.abs(p - y)[b == j].mean():6.1f}" for j in range(4))
            print(f"    alpha {alpha:.2f}: OOF {w:6.2f} (Δ {w - w0:+.2f})  test {wt:6.2f} (Δ {wt - wt0:+.2f})  OOF bin MAE {mae}", flush=True)


if __name__ == "__main__":
    main()
