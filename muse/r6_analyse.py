"""Round 6 analysis: ensembles of ``cv_gru.py`` outputs (OOF over train+val, fold-average test).

- arm ensembles (all groups whose name starts with the arm prefix) on clean OOF and on every
  stress scenario, with the soft trim gate fitted inside the participant folds;
- paired participant bootstrap of arm B vs arm A;
- countdown fusion at decode time: p~_k ∝ p_k * (p~_{k-1} shifted by one 5-s cell) ** beta,
  i.e. the previous belief moved forward in time, tuned on OOF and checked on test;
- the seen/unseen gap from a record-fold run (``SEEN_<name>``) vs its participant-fold twin.

    python muse/r6_analyse.py --cv <dir with oof_*.npy, test_*.npy, cv_results.jsonl>
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlib  # noqa: E402
from features import start_features  # noqa: E402

EDGES_COARSE = np.array([0, 10, 20, 30, 40, 55, 70, 90, 120, 160, 200, 250, 300, 375, 450, 525,
                         600, 750, 900, 1100, 1350, 1801.0])
EDGES_FINE = np.r_[np.arange(0, 121, 5), [140, 160, 180, 200, 225, 250, 275, 300, 350, 400,
                                          450, 500, 550, 600, 700, 800, 900, 1050, 1200, 1400, 1801]].astype(float)


def to_cells(P):
    """(n, K) class posterior (or (n, 360) cells) -> (n, 360) cells."""
    if P.shape[1] == mlib.N_CELLS:
        return P
    edges = {len(EDGES_FINE) - 1: EDGES_FINE, len(EDGES_COARSE) - 1: EDGES_COARSE}[P.shape[1]]
    cls = np.clip(np.digitize(mlib.CELL_VALUES + 2.5, edges[1:-1]), 0, len(edges) - 2)
    S = np.zeros((len(edges) - 1, mlib.N_CELLS))
    S[cls, np.arange(mlib.N_CELLS)] = 1.0
    return P @ (S / np.maximum(S.sum(1, keepdims=True), 1))


def trim_gate(P, k, q, lo=180, hi=300):
    Ntot = k[:, None] + 1 + np.round(mlib.CELL_VALUES[None] / 5.0)
    r = P * ((Ntot >= lo) & (Ntot <= hi))
    rs = r.sum(1, keepdims=True)
    mixed = (1 - q[:, None]) * P + q[:, None] * np.where(rs > 0, r / np.maximum(rs, 1e-12), P) * P.sum(1, keepdims=True)
    return np.where(rs > 0, mixed, P)


def countdown(P, rec, beta):
    """Recursive fusion with the previous window's belief shifted forward by 5 s."""
    if beta == 0:
        return P
    out = np.empty_like(P)
    for g in np.unique(rec):
        idx = np.flatnonzero(rec == g)
        prev = None
        for i in idx:
            p = P[i] / max(P[i].sum(), 1e-12)
            if prev is not None:
                sh = np.r_[prev[1:], 1e-6]                 # remaining time falls by one cell
                p = p * (sh / sh.sum() + 1e-6) ** beta
                p /= p.sum()
            out[i] = prev = p
    return out


def score(P, y, k, rec):
    return mlib.score(y, mlib.decode(P, k, mlib.CELL_VALUES), rec)


def boot(per_a, per_b, subj, n=2000, seed=0):
    """Paired participant bootstrap of mean(per_b - per_a): mean and 95% CI."""
    rng = np.random.default_rng(seed)
    us = np.unique(subj)
    d = per_b - per_a
    by = {u: d[subj == u] for u in us}
    stats = [np.mean(np.concatenate([by[u] for u in rng.choice(us, len(us))])) for _ in range(n)]
    return d.mean(), np.percentile(stats, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", type=Path, required=True)
    args = ap.parse_args()
    res = [json.loads(line) for f in sorted(args.cv.rglob("cv_results.jsonl")) for line in f.read_text().splitlines()]
    files = {p.stem: p for p in args.cv.rglob("*.npy")}
    ds = [mlib.load("train"), mlib.load("val")]
    st = [mlib.structure(d) for d in ds]
    y = np.concatenate([d["y"] for d in ds]).astype(float)
    k = np.concatenate([s[1] for s in st])
    rec = np.concatenate([s[0] + 100000 * i for i, s in enumerate(st)])
    subj_rec = np.concatenate([d["rec_subject"] for d in ds])     # per recording, in np.unique(rec) order
    dt = mlib.load("test")
    rect, kt, _, _ = mlib.structure(dt)
    yt = dt["y"].astype(float)

    print("=== single groups (from cv_results.jsonl) ===")
    for r in res:
        s = " ".join(f"{t}:{v:.2f}" for t, v in r.get("stress", {}).items())
        print(f"  {r['name']:16s} OOF {r['oof_wbmae']:6.2f}  test {r['test_wbmae']:6.2f}  {s}")

    # soft trim gate, fitted inside the same participant folds as cv_gru.py
    fs = float(mlib.meta()["sfreq"])
    stv = np.concatenate([np.stack([start_features(d["sig"][:, o:o + 640], fs) for o in d["rec_off"]]) for d in ds])
    ste = np.stack([start_features(dt["sig"][:, o:o + 640], fs) for o in dt["rec_off"]])
    grid = np.concatenate([np.abs(s[3][np.cumsum(d["rec_n"]) - 1]) < 1e-3 for s, d in zip(st, ds)])
    q_tv = np.zeros(len(grid))
    for tr, te in GroupKFold(5).split(stv, groups=subj_rec):
        mu, sd = stv[tr].mean(0), stv[tr].std(0) + 1e-6
        clf = LogisticRegression(C=0.1, max_iter=5000).fit((stv[tr] - mu) / sd, grid[tr])
        q_tv[te] = 1 - clf.predict_proba((stv[te] - mu) / sd)[:, 1]
    mu, sd = stv.mean(0), stv.std(0) + 1e-6
    q_te = 1 - LogisticRegression(C=0.1, max_iter=5000).fit((stv - mu) / sd, grid).predict_proba((ste - mu) / sd)[:, 1]
    qw, qwt = q_tv[np.unique(rec, return_inverse=True)[1]], q_te[rect]

    names = [r["name"] for r in res if r.get("folds") != "record"]
    arms = sorted({n.split("_")[0] for n in names})
    ens = {}
    for arm in arms:
        g = [n for n in names if n.split("_")[0] == arm]
        tags = sorted({t for n in g for t in next(r for r in res if r["name"] == n).get("stress", {})} | {""})
        out = {}
        for tag in tags:
            Ps = []
            for n in g:
                key = f"oof_{n}" + (f"_{tag}" if tag else "")
                if key not in files:                      # groups without this scenario (no REVE): clean
                    key = f"oof_{n}_{tag.replace('_stack0', '')}" if tag and f"oof_{n}_{tag.replace('_stack0', '')}" in files else f"oof_{n}"
                Ps.append(to_cells(np.load(files[key])))
            P = trim_gate(np.mean(Ps, 0), k, qw)
            out[tag or "clean"] = score(P, y, k, rec)
        Pt = trim_gate(np.mean([to_cells(np.load(files[f"test_{n}"])) for n in g], 0), kt, qwt)
        out["test"] = mlib.score(yt, mlib.decode(Pt, kt, mlib.CELL_VALUES), rect)
        ens[arm] = (g, out, Pt)
        print(f"\n=== arm {arm}: {len(g)} groups {g} (soft trim gate) ===")
        for t, (w, _, _) in out.items():
            print(f"  {t:16s} W-bMAE {w:6.2f}")

    if "A" in ens and "B" in ens:
        print("\n=== arm B vs arm A, paired participant bootstrap (negative = B better) ===")
        for t in ens["A"][1]:
            if t in ens["B"][1] and t != "test":
                m, ci = boot(ens["A"][1][t][2], ens["B"][1][t][2], subj_rec)   # per-recording scores
                print(f"  {t:16s} delta {m:+.2f}  95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]")
        print(f"  test (40 recs)   A {ens['A'][1]['test'][0]:.2f}  B {ens['B'][1]['test'][0]:.2f}")

    print("\n=== countdown fusion on the clean ensembles (beta tuned on OOF) ===")
    for arm, (g, out, Pt) in ens.items():
        P = trim_gate(np.mean([to_cells(np.load(files[f"oof_{n}"])) for n in g], 0), k, qw)
        for beta in (0.0, 0.1, 0.2, 0.3, 0.5):
            w = score(countdown(P, rec, beta), y, k, rec)[0]
            wt = mlib.score(yt, mlib.decode(countdown(Pt, rect, beta), kt, mlib.CELL_VALUES), rect)[0]
            print(f"  arm {arm} beta {beta:.1f}: OOF {w:6.2f}  test {wt:6.2f}")

    seen = [r for r in res if r.get("folds") == "record"]
    for r in seen:
        twin = next((x for x in res if x["name"] == "A_" + r["name"].split("_", 1)[1] and x.get("folds") != "record"), None)
        if twin:
            print(f"\n=== seen/unseen gap: {r['name']} record folds OOF {r['oof_wbmae']:.2f} vs participant folds "
                  f"{twin['oof_wbmae']:.2f} -> unseen costs {twin['oof_wbmae'] - r['oof_wbmae']:+.2f} ===")


if __name__ == "__main__":
    main()
