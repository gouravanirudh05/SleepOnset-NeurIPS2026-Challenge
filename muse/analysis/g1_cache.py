"""Cache labels, structure and trim-gate P(on-grid) (v1 and v2, participant folds) for fast ensemble analysis."""
import os, sys
os.environ["SLEEP_CLASSES"] = "fine"
sys.path.insert(0, "/home/gourav-anirudh/Desktop/Sleep/Sleep_Onset/muse")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import cv_gru
from features import start_features, start_features_v2, device_start
from mlib import load
seqs, subj, y, k, rec, r, (yt, kt, rect, tseqs) = cv_gru.build()[:7]
firsts = lambda s: [load(s)["sig"][:, o:o + 640].astype(np.float64) for o in load(s)["rec_off"]]
W_tv, W_te = firsts("train") + firsts("val"), firsts("test")
grid = np.array([abs(s_[5][-1]) < 1e-3 for s_ in seqs]); grid_te = np.array([abs(s_[5][-1]) < 1e-3 for s_ in tseqs])
def fit_pred(Ftr, ytr, Fte, C):
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    return LogisticRegression(C=C, max_iter=5000).fit((Ftr - mu) / sd, ytr).predict_proba((Fte - mu) / sd)[:, 1]
out = {}
for v, fn, rule, C in (("v1", start_features, False, 0.1), ("v2", start_features_v2, True, 1.0)):
    F, Ft = np.stack([fn(w, 128.0) for w in W_tv]), np.stack([fn(w, 128.0) for w in W_te])
    Z, Zt = (np.array([device_start(w) for w in W_tv]), np.array([device_start(w) for w in W_te])) if rule else \
            (np.zeros(len(F), bool), np.zeros(len(Ft), bool))
    p = np.zeros(len(F))
    for tr, te in GroupKFold(5).split(F, groups=subj):
        trn = tr[~Z[tr]]
        p[te] = fit_pred(F[trn], grid[trn], F[te], C)
    pt = fit_pred(F[~Z], grid[~Z], Ft, C)
    p[Z], pt[Zt] = 1.0, 1.0
    out[f"p_oof_{v}"], out[f"p_test_{v}"] = p, pt
np.savez("g_cache.npz", y=y, k=k, rec=rec, subj=np.asarray(subj), yt=yt, kt=kt, rect=rect, grid=grid, grid_te=grid_te, **out)
print("ok")
