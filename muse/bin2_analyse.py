"""Where does the 90-300 s error come from, and can calibration / smoothing fix it?

Runs on ``cv_gru.py`` outputs (participant-fold OOF over train+val; fold-average test).
Uses the arm-A ensemble with the soft trim gate (as ``r6_analyse.py``).

    python muse/bin2_analyse.py --cv ../data/muse_runs/r6 --groups A_cls_reve A_cls_reve_dev A_lat_reve A_lat
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlib  # noqa: E402
from r6_analyse import to_cells, trim_gate  # noqa: E402
from features import start_features  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

V = mlib.CELL_VALUES
BINS = ["0-40", "40-90", "90-300", "300-600"]


def dec(P, k):
    return mlib.decode(P, k, V)


def report(tag, P, y, k, rec, base=None):
    p = dec(P, k)
    w, _, per = mlib.score(y, p, rec)
    b = mlib.bin_of(y)
    mae = [np.abs(p - y)[b == j].mean() for j in range(4)]
    s = f"  {tag:44s} W-bMAE {w:6.2f}  bin MAE " + " ".join(f"{m:6.1f}" for m in mae)
    if base is not None:
        s += f"   (Δ {w - base:+.2f})"
    print(s, flush=True)
    return w


def temper(P, T):
    Q = np.power(np.maximum(P, 1e-12), 1.0 / T)
    return Q / Q.sum(1, keepdims=True)


def survival_prior(onsets, k):
    """Prior over remaining-time cells at window k given N2 not yet reached (onset cells from train)."""
    h = np.bincount(np.minimum((onsets // 5).astype(int), 359), minlength=360).astype(float) + 1e-3
    out = np.zeros((len(k), 360))
    for i, kk in enumerate(k):
        rem = np.arange(360) - (kk + 1)
        ok = rem >= 0
        out[i, rem[ok]] = h[ok]
    return out / out.sum(1, keepdims=True)


def mix_smooth(P, rec, lam):
    """p~_k = (1 - lam) p_k + lam * shift(p~_{k-1}): a mixture, so it broadens instead of sharpening."""
    if lam == 0:
        return P
    out = np.empty_like(P)
    for g in np.unique(rec):
        prev = None
        for i in np.flatnonzero(rec == g):
            p = P[i]
            if prev is not None:
                p = (1 - lam) * p + lam * np.r_[prev[1:], 0.0]
                p = p / p.sum()
            out[i] = prev = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", type=Path, required=True)
    ap.add_argument("--groups", nargs="+", required=True)
    args = ap.parse_args()
    files = {p.stem: p for p in args.cv.rglob("*.npy")}
    ds = [mlib.load("train"), mlib.load("val")]
    st = [mlib.structure(d) for d in ds]
    y = np.concatenate([d["y"] for d in ds]).astype(float)
    k = np.concatenate([s[1] for s in st])
    r = np.concatenate([s[3] for s in st])
    rec = np.concatenate([s[0] + 100000 * i for i, s in enumerate(st)])
    subj_rec = np.concatenate([d["rec_subject"] for d in ds])
    dt = mlib.load("test")
    rect, kt, _, rt = mlib.structure(dt)
    yt = dt["y"].astype(float)

    # soft trim gate inside the participant folds (same as r6_analyse.py)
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
    inv = np.unique(rec, return_inverse=True)[1]
    P = trim_gate(np.mean([to_cells(np.load(files[f"oof_{g}"])) for g in args.groups], 0), k, q[inv])
    Pt = trim_gate(np.mean([to_cells(np.load(files[f"test_{g}"])) for g in args.groups], 0), kt, qt[rect])
    P /= P.sum(1, keepdims=True)
    Pt /= Pt.sum(1, keepdims=True)
    b, bt = mlib.bin_of(y), mlib.bin_of(yt)

    print("=== 1. baseline (arm-A ensemble + soft trim gate) ===")
    w0 = report("OOF", P, y, k, rec)
    wt0 = report("test", Pt, yt, kt, rect)

    print("\n=== 2. is the 90-300 s error an information limit? ===")
    onsets = np.concatenate([5 * d["rec_n"] for d in ds]).astype(float)
    Pr = survival_prior(onsets, k)
    report("structure-only prior (no EEG), OOF", Pr, y, k, rec, w0)
    cell = np.clip((r / 5).astype(int), 0, 359)
    cdf = np.cumsum(P, 1)
    cdfr = np.cumsum(Pr, 1)
    for thr, nm in ((40, "r<40s"), (90, "r<90s"), (300, "r<300s"), (600, "r<600s")):
        j = int(thr / 5) - 1
        lab = (r < thr).astype(int)
        print(f"  discriminate {nm:7s}: AUC model {roc_auc_score(lab, cdf[:, j]):.3f}  vs prior {roc_auc_score(lab, cdfr[:, j]):.3f}")
    nll = -np.log(np.maximum(P[np.arange(len(r)), cell], 1e-9))
    nllr = -np.log(np.maximum(Pr[np.arange(len(r)), cell], 1e-9))
    for j in range(4):
        print(f"  bin {BINS[j]:8s}: log-lik gain over prior {np.mean(nllr[b == j] - nll[b == j]):+.2f} nats")

    print("\n=== 3. decision trade-off vs posterior uncertainty in 90-300 s ===")
    p = dec(P, k)
    for j in range(4):
        m = b == j
        print(f"  bin {BINS[j]:8s}: share of mass in own bin {P[m][:, (mlib.bin_of(np.minimum(V, 600)) == j)].sum(1).mean():.2f}; "
              f"mean posterior median {np.median(np.where(np.cumsum(P[m], 1) >= 0.5, V, 1e9).min(1)):6.0f}s; "
              f"decoded median {np.median(p[m]):6.0f}s; true median {np.median(y[m]):6.0f}s")
    # oracle bin: decode within the true bin's support only (upper bound for a perfect bin classifier)
    Po = P.copy()
    vb = mlib.bin_of(np.minimum(V, 600))
    for j in range(4):
        m = b == j
        Po[np.ix_(m, vb != j)] = 0
    Po /= np.maximum(Po.sum(1, keepdims=True), 1e-12)
    report("ORACLE: true bin known (upper bound)", Po, y, k, rec, w0)
    # oracle only for "is it 90-300 vs elsewhere"
    Po2 = P.copy()
    m2 = b == 2
    Po2[np.ix_(m2, vb != 2)] = 0
    Po2[np.ix_(~m2, vb == 2)] = 0
    Po2 /= np.maximum(Po2.sum(1, keepdims=True), 1e-12)
    report("ORACLE: only 'in 90-300 or not' known", Po2, y, k, rec, w0)

    print("\n=== 4. calibration: is the posterior over-confident? ===")
    pit = cdf[np.arange(len(r)), cell] - 0.5 * P[np.arange(len(r)), cell]
    for j in range(4):
        u = pit[b == j]
        print(f"  bin {BINS[j]:8s}: PIT mean {u.mean():.2f}  central-80% coverage {np.mean((u > .1) & (u < .9)):.2f} (0.80 ideal)")
    print("  temperature (T>1 flattens):")
    for T in (0.8, 1.0, 1.2, 1.5, 2.0, 3.0):
        report(f"T={T}", temper(P, T), y, k, rec, w0)
    print("  shrink toward the survival prior, p' = (1-e) p + e prior:")
    for e in (0.05, 0.1, 0.2, 0.3):
        report(f"e={e}", (1 - e) * P + e * Pr, y, k, rec, w0)
    print("  mixture smoothing with last step's belief moved 5 s forward:")
    for lam in (0.2, 0.4, 0.6, 0.8):
        report(f"lambda={lam}", mix_smooth(P, rec, lam), y, k, rec, w0)

    print("\n=== 5. jitter: does smoothing the point prediction help? ===")
    d = np.concatenate([np.diff(p[rec == g]) for g in np.unique(rec)])
    print(f"  prediction rises in {np.mean(d > 0):.1%} of steps; |step| median {np.median(np.abs(d)):.1f}s")
    for L in (2, 3, 5):
        ps = p.copy()
        for g in np.unique(rec):
            i = np.flatnonzero(rec == g)
            for t in range(len(i)):
                lo = max(0, t - L + 1)
                ps[i[t]] = np.median(p[i[lo:t + 1]] - 5 * (t - np.arange(lo, t + 1)))   # past predictions aged to now
        ps = np.clip(ps, 0, 600)
        w = mlib.score(y, ps, rec)[0]
        print(f"  median of last {L} aged predictions: W-bMAE {w:6.2f} (Δ {w - w0:+.2f})")

    print("\n=== 6. best calibration settings, checked on test (tuned on OOF only) ===")
    cands = {f"T={T}": (lambda X, kk, rr, T=T: temper(X, T)) for T in (1.2, 1.5, 2.0)}
    cands.update({f"lambda={l}": (lambda X, kk, rr, l=l: mix_smooth(X, rr, l)) for l in (0.4, 0.6)})
    for nm, f in cands.items():
        w = mlib.score(y, dec(f(P, k, rec), k), rec)[0]
        wt = mlib.score(yt, dec(f(Pt, kt, rect), kt), rect)[0]
        print(f"  {nm:12s} OOF {w:6.2f} (Δ {w - w0:+.2f})   test {wt:6.2f} (Δ {wt - wt0:+.2f})")


if __name__ == "__main__":
    main()
