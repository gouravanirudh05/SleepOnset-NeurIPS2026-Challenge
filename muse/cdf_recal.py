"""Quantile (CDF) recalibration of the ensemble posterior (Kuleshov et al., ICML 2018).

Temperature changes the posterior's width; this fixes its *location* bias. An isotonic map R
sends the predicted CDF value at the truth, F(r), to its empirical frequency, and the new CDF
is R(F(v)) at every cell. R is cross-fitted over the participant folds (OOF never sees its own
fold), optionally one map per elapsed-time stratum, then applied once to test.

    python muse/cdf_recal.py --cv ../data/muse_runs/r6 --groups A_cls_reve A_cls_reve_dev A_lat_reve A_lat
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlib  # noqa: E402
import bin2_analyse as B  # noqa: E402


def fit_map(F_true, n=4000, seed=0):
    """Isotonic R with R(p) ~ P(F(r) <= p), from the CDF values at the truth."""
    rng = np.random.default_rng(seed)
    u = F_true if len(F_true) <= n else rng.choice(F_true, n, replace=False)
    u = np.sort(u)
    emp = np.arange(1, len(u) + 1) / len(u)
    return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(np.r_[0, u, 1], np.r_[0, emp, 1])


def apply_map(P, R, blend=1.0):
    cdf = np.cumsum(P, 1)
    new = R.predict(cdf.ravel()).reshape(cdf.shape)
    new = blend * new + (1 - blend) * cdf
    new = np.maximum.accumulate(new, 1)
    new[:, -1] = 1.0
    out = np.diff(np.c_[np.zeros(len(P)), new], axis=1)
    return np.maximum(out, 0) / np.maximum(out.sum(1, keepdims=True), 1e-12)


def strata(k, edges):
    return np.digitize(k, edges)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", type=Path, required=True)
    ap.add_argument("--groups", nargs="+", required=True)
    args = ap.parse_args()
    # reuse the data / ensemble construction of bin2_analyse
    import contextlib, io
    files = {p.stem: p for p in args.cv.rglob("*.npy")}
    ds = [mlib.load("train"), mlib.load("val")]
    st = [mlib.structure(d) for d in ds]
    y = np.concatenate([d["y"] for d in ds]).astype(float)
    k = np.concatenate([s[1] for s in st]); r = np.concatenate([s[3] for s in st])
    rec = np.concatenate([s[0] + 100000 * i for i, s in enumerate(st)])
    subj_rec = np.concatenate([d["rec_subject"] for d in ds])
    dt = mlib.load("test"); rect, kt, _, rt = mlib.structure(dt); yt = dt["y"].astype(float)
    from features import start_features
    from sklearn.linear_model import LogisticRegression
    fs = float(mlib.meta()["sfreq"])
    stv = np.concatenate([np.stack([start_features(d["sig"][:, o:o + 640], fs) for o in d["rec_off"]]) for d in ds])
    ste = np.stack([start_features(dt["sig"][:, o:o + 640], fs) for o in dt["rec_off"]])
    grid = np.concatenate([np.abs(s[3][np.cumsum(d["rec_n"]) - 1]) < 1e-3 for s, d in zip(st, ds)])
    q = np.zeros(len(grid))
    folds = list(GroupKFold(5).split(stv, groups=subj_rec))
    for tr, te in folds:
        mu, sd = stv[tr].mean(0), stv[tr].std(0) + 1e-6
        q[te] = 1 - LogisticRegression(C=0.1, max_iter=5000).fit((stv[tr] - mu) / sd, grid[tr]).predict_proba((stv[te] - mu) / sd)[:, 1]
    mu, sd = stv.mean(0), stv.std(0) + 1e-6
    qt = 1 - LogisticRegression(C=0.1, max_iter=5000).fit((stv - mu) / sd, grid).predict_proba((ste - mu) / sd)[:, 1]
    inv = np.unique(rec, return_inverse=True)[1]
    P = B.trim_gate(np.mean([B.to_cells(np.load(files[f"oof_{g}"])) for g in args.groups], 0), k, q[inv])
    Pt = B.trim_gate(np.mean([B.to_cells(np.load(files[f"test_{g}"])) for g in args.groups], 0), kt, qt[rect])
    P /= P.sum(1, keepdims=True); Pt /= Pt.sum(1, keepdims=True)
    cell = np.clip((r / 5).astype(int), 0, 359)
    Ftrue = np.cumsum(P, 1)[np.arange(len(r)), cell] - 0.5 * P[np.arange(len(r)), cell]
    win_fold = np.zeros(len(y), int)
    for f, (tr, te) in enumerate(folds):
        win_fold[np.isin(inv, te)] = f
    w0 = mlib.score(y, B.dec(P, k), rec)[0]
    wt0 = mlib.score(yt, B.dec(Pt, kt), rect)[0]
    print(f"baseline: OOF {w0:.2f}  test {wt0:.2f}")
    for name, edges in [("global", []), ("3 elapsed strata (<2, 2-6, >6 min)", [24, 72]),
                        ("5 elapsed strata", [12, 36, 72, 144])]:
        for blend in (0.5, 1.0):
            Q = np.empty_like(P)
            sk, skt = strata(k, edges), strata(kt, edges)
            for f in range(5):
                m_te, m_tr = win_fold == f, win_fold != f
                for s in np.unique(sk):
                    sel_tr, sel_te = m_tr & (sk == s), m_te & (sk == s)
                    if sel_te.any():
                        Q[sel_te] = apply_map(P[sel_te], fit_map(Ftrue[sel_tr]), blend)
            Qt = np.empty_like(Pt)
            for s in np.unique(skt):
                Qt[skt == s] = apply_map(Pt[skt == s], fit_map(Ftrue[sk == s]), blend)
            w, _, _ = mlib.score(y, B.dec(Q, k), rec)
            wt = mlib.score(yt, B.dec(Qt, kt), rect)[0]
            b = mlib.bin_of(y); p = B.dec(Q, k)
            mae = " ".join(f"{np.abs(p - y)[b == j].mean():6.1f}" for j in range(4))
            print(f"  {name:36s} blend {blend:.1f}: OOF {w:6.2f} (Δ {w - w0:+.2f})  test {wt:6.2f} (Δ {wt - wt0:+.2f})  OOF bin MAE {mae}", flush=True)


if __name__ == "__main__":
    main()
