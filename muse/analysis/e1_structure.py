"""Decode-time structure on ensemble OOF/test posteriors (cell grid):
soft trim gate (shipped) + optional on-grid cap and lattice snapping, all
weighted by P(on-grid) from the start detector (fitted within folds).

    python e1_structure.py groupA+groupB+... [...]
"""
import os, sys
os.environ["SLEEP_CLASSES"] = "fine"
sys.path.insert(0, "/home/gourav-anirudh/Desktop/Sleep/Sleep_Onset/muse")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import cv_gru
from features import start_features
from mlib import *
O = "/home/gourav-anirudh/Desktop/Sleep/data/muse_cv"
seqs, subj, y, k, rec, r, (yt, kt, rect, tseqs) = cv_gru.build()[:7]
st = lambda s: np.stack([start_features(load(s)["sig"][:, o:o + 640], 128.0) for o in load(s)["rec_off"]])
St, Ste = np.concatenate([st("train"), st("val")]), st("test")
grid = np.array([abs(s_[5][-1]) < 1e-3 for s_ in seqs]); grid_te = np.array([abs(s_[5][-1]) < 1e-3 for s_ in tseqs])
p_oof = np.zeros(len(seqs))
for tr, te in GroupKFold(5).split(St, groups=subj):
    mu, sd = St[tr].mean(0), St[tr].std(0) + 1e-6
    p_oof[te] = LogisticRegression(C=0.1, max_iter=5000).fit((St[tr] - mu) / sd, grid[tr]).predict_proba((St[te] - mu) / sd)[:, 1]
mu, sd = St.mean(0), St.std(0) + 1e-6
p_test = LogisticRegression(C=0.1, max_iter=5000).fit((St - mu) / sd, grid).predict_proba((Ste - mu) / sd)[:, 1]
EF = EDGES_FINE; EC = np.array([0, 10, 20, 30, 40, 55, 70, 90, 120, 160, 200, 250, 300, 375, 450, 525, 600, 750, 900, 1100, 1350, 1801.0])
def S(E):
    c = np.clip(np.digitize(CELL_VALUES + 2.5, E[1:-1]), 0, len(E) - 2); M = np.zeros((len(E) - 1, N_CELLS)); M[c, np.arange(N_CELLS)] = 1; return M / M.sum(1, keepdims=True)
def cells(n, split):
    p = np.load(f"{O}/{'oof' if split == 'oof' else 'test'}_{n}.npy").astype(float)
    return p if p.shape[1] == N_CELLS else p @ (S(EF) if p.shape[1] == len(EF) - 1 else S(EC))
def restrict(P, ok):
    R = P * ok; z = R.sum(1, keepdims=True)
    return np.where(z > 0, R / np.maximum(z, 1e-12), P)
def structured(P, kk, rr, p_grid, gate=True, lam_lat=0.0, cap_on=None):
    out = np.empty(len(kk))
    for j, q in enumerate(np.unique(rr)):
        m = rr == q; Pm = P[m]; km = kk[m]
        Ntot = km[:, None] + 1 + np.round(CELL_VALUES[None, :] / 5)
        on = Pm
        if cap_on: on = restrict(on, Ntot <= cap_on)
        if lam_lat > 0:
            lat_ok = ((np.round(CELL_VALUES / 5)[None, :] + km[:, None] + 1) % 6 == 0)
            on = lam_lat * restrict(on, lat_ok) + (1 - lam_lat) * on
        if gate:
            qg = p_grid[j]
            Pm = qg * on + (1 - qg) * restrict(Pm, (Ntot >= 180) & (Ntot <= 300))
        else:
            Pm = on
        out[m] = decode(Pm, km, CELL_VALUES)
    return out
def report(PO, PT, tag, **kw):
    a = score(y, structured(PO, k, rec, p_oof, **kw), rec)[2]; b = score(yt, structured(PT, kt, rect, p_test, **kw), rect)[2]
    print(f"   {tag:30s} OOF {a.mean():6.2f} (on {a[grid].mean():5.2f} off {a[~grid].mean():5.2f}) | test {b.mean():6.2f} (on {b[grid_te].mean():5.2f} off {b[~grid_te].mean():5.2f})", flush=True)
    return a, b
for arg in sys.argv[1:]:
    ns = arg.split("+")
    PO = np.mean([cells(n, "oof") for n in ns], 0); PT = np.mean([cells(n, "test") for n in ns], 0)
    print(arg)
    report(PO, PT, "no gate", gate=False)
    report(PO, PT, "trim gate (shipped)")
    report(PO, PT, "+ on-grid cap 300", cap_on=300)
    for lam in (0.3, 0.6, 0.9):
        report(PO, PT, f"+ cap + lattice snap {lam}", cap_on=300, lam_lat=lam)
