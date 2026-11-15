"""Local stand-in for the sealed score: W-bMAE on unseen sleepers (participant folds) and on seen
sleepers (record folds), macro-averaged, with a paired participant bootstrap between builds.

A build is a weighted list of groups; each group names its participant-fold run and its record-fold
run (the ``oof_<name>.npy`` files written by cv_gru.py). Posteriors are averaged, passed through the
soft trim gate (cross-fitted the same way as the folds), and decoded with the weighted median.

    python muse/sealed_score.py --cv ../data/muse_runs/r6 --builds reve_tv r5
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlib  # noqa: E402
from features import start_features  # noqa: E402
from r6_analyse import to_cells, trim_gate  # noqa: E402

V = mlib.CELL_VALUES
SHARED = [("A_cls_postextra", "S_cls_postextra", 1), ("A_cls_l2", "S_cls_l2", 1), ("A_lat", "S_lat", 1)]
# (participant-fold run, record-fold run, weight); cls_reve has weight 2 because both builds carry it
# twice (seed offsets 0 and 4)
BUILDS = {
    "r5": [("A_cls_reve", "SEEN_cls_reve", 2), ("A_cls_reve_dev", "S5_cls_reve_dev", 1),
           ("A_cls_reve_drop04", "S5_cls_reve_drop04", 1), ("A_lat_reve", "S5_lat_reve", 1),
           ("A_lat_reve_drop04", "S5_lat_reve_drop04", 1)] + SHARED,
    "reve_tv": [("R4_cls_reve", "SV_cls_reve", 2), ("V_cls_reve_dev", "SV_cls_reve_dev", 1),
                ("V_cls_reve_drop04", "SV_cls_reve_drop04", 1), ("V_lat_reve", "SV_lat_reve", 1),
                ("V_lat_reve_drop04", "SV_lat_reve_drop04", 1)] + SHARED,
}
BUILDS["both"] = BUILDS["r5"][:5] + BUILDS["reve_tv"][:5] + [(a, b, 2 * w) for a, b, w in SHARED]
HALVES = ("unseen", "seen")


def gate_q(stv, grid, folds):
    """Cross-fitted P(trimmed) per recording from start-of-recording features."""
    q = np.zeros(len(grid))
    for tr, te in folds:
        mu, sd = stv[tr].mean(0), stv[tr].std(0) + 1e-6
        lr = LogisticRegression(C=0.1, max_iter=5000).fit((stv[tr] - mu) / sd, grid[tr])
        q[te] = 1 - lr.predict_proba((stv[te] - mu) / sd)[:, 1]
    return q


def boot_macro(d_un, d_se, subj, n=2000, seed=0):
    """Paired participant bootstrap of the macro delta; one resample of participants serves both halves."""
    rng = np.random.default_rng(seed)
    us = np.unique(subj)
    by = [{u: d[subj == u] for u in us} for d in (d_un, d_se)]
    stats = []
    for _ in range(n):
        pick = rng.choice(us, len(us))
        stats.append(np.mean([np.mean(np.concatenate([b[u] for u in pick])) for b in by]))
    return 0.5 * (d_un.mean() + d_se.mean()), np.percentile(stats, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", type=Path, required=True)
    ap.add_argument("--builds", nargs="+", default=list(BUILDS))
    ap.add_argument("--no-gate", action="store_true")
    args = ap.parse_args()
    files = {p.stem: p for p in args.cv.rglob("oof_*.npy")}

    ds = [mlib.load("train"), mlib.load("val")]
    st = [mlib.structure(d) for d in ds]
    y = np.concatenate([d["y"] for d in ds]).astype(float)
    k = np.concatenate([s[1] for s in st])
    rec = np.concatenate([s[0] + 100000 * i for i, s in enumerate(st)])
    inv = np.unique(rec, return_inverse=True)[1]
    subj = np.concatenate([d["rec_subject"] for d in ds])
    fs = float(mlib.meta()["sfreq"])
    stv = np.concatenate([np.stack([start_features(d["sig"][:, o:o + 640], fs) for o in d["rec_off"]]) for d in ds])
    grid = np.concatenate([np.abs(s[3][np.cumsum(d["rec_n"]) - 1]) < 1e-3 for s, d in zip(st, ds)])
    q = {"unseen": gate_q(stv, grid, GroupKFold(5).split(stv, groups=subj)),
         "seen": gate_q(stv, grid, KFold(5, shuffle=True, random_state=0).split(stv))}

    per, bins = {}, {}
    print(f"{'build':10s} {'unseen':>8s} {'seen':>8s} {'macro':>8s}   bin MAE unseen | seen")
    for b in args.builds:
        row, ok = {}, True
        for h, col in zip(HALVES, (0, 1)):
            groups = BUILDS[b]
            miss = [g[col] for g in groups if f"oof_{g[col]}" not in files]
            if miss:
                print(f"{b:10s} {h}: missing {miss}")
                ok = False
                continue
            wsum = sum(g[2] for g in groups)
            P = sum(g[2] * to_cells(np.load(files[f"oof_{g[col]}"])) for g in groups) / wsum
            if not args.no_gate:
                P = trim_gate(P, k, q[h][inv])
            P /= P.sum(1, keepdims=True)
            p = mlib.decode(P, k, V)
            w, _, pr = mlib.score(y, p, rec)
            row[h] = w
            per[b, h] = np.asarray(pr)
            yb = mlib.bin_of(y)
            bins[b, h] = " ".join(f"{np.abs(p - y)[yb == j].mean():5.1f}" for j in range(4))
        if ok:
            print(f"{b:10s} {row['unseen']:8.2f} {row['seen']:8.2f} {np.mean(list(row.values())):8.2f}   "
                  f"{bins[b, 'unseen']} | {bins[b, 'seen']}")

    done = [b for b in args.builds if all((b, h) in per for h in HALVES)]
    if len(done) > 1:
        print("\npaired participant bootstrap, delta = row - column (negative = row better)")
        for i, a in enumerate(done):
            for c in done[i + 1:]:
                d_un, d_se = per[a, "unseen"] - per[c, "unseen"], per[a, "seen"] - per[c, "seen"]
                m, ci = boot_macro(d_un, d_se, subj)
                print(f"  {a} - {c}: unseen {d_un.mean():+.2f}  seen {d_se.mean():+.2f}  "
                      f"macro {m:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")


if __name__ == "__main__":
    main()
