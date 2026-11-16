"""Does DC drift over the first L windows separate fresh device starts from trimmed starts (open subset)?"""
import sys
sys.path.insert(0, "/home/gourav-anirudh/Desktop/Sleep/Sleep_Onset/muse")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from mlib import load
C = np.load("g_cache.npz"); D = np.load("detect_feats.npz"); F, Z = D["F"], D["Z"]
g, subj = C["grid"], C["subj"]; open_ = ~Z
def drift_feats(L):
    out = []
    for s in ("train", "val"):
        d = load(s)
        for o, n in zip(d["rec_off"], d["rec_n"]):
            m = min(L, int(n))
            x = d["sig"][:, o:o + m * 640].astype(np.float64).reshape(4, m, 640)
            wm = np.median(x, -1)                       # per-window DC (robust)
            t = np.arange(m) - (m - 1) / 2
            slope = (wm * t).sum(1) / (t ** 2).sum()
            Lg = lambda v: np.log(np.abs(v) + 1e-3)
            out.append(np.r_[Lg(slope), Lg(wm.std(1)), Lg(wm[:, -1] - wm[:, 0]), Lg(np.median(np.abs(np.diff(wm, axis=1)), 1))])
    return np.array(out)
def cv(X, Cc=1.0):
    p = np.zeros(len(g))
    for tr, te in GroupKFold(5).split(X, groups=subj):
        trn = tr[open_[tr]]
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(C=Cc, max_iter=5000)).fit(X[trn], g[trn]).predict_proba(X[te])[:, 1]
    po = np.clip(p[open_], 1e-4, 1 - 1e-4)
    return roc_auc_score(g[open_], po), log_loss(g[open_], po), ((po > 0.5) != g[open_]).sum(), p
print("first window only: AUC %.4f LL %.3f err %d" % cv(F)[:3])
for L in (6, 12, 24):
    Dr = drift_feats(L)
    for Cc in (0.3, 1.0):
        print(f"L={L:2d} C={Cc}: drift only AUC %.4f LL %.3f err %d | first window + drift AUC %.4f LL %.3f err %d" % (cv(Dr, Cc)[:3] + cv(np.c_[F, Dr], Cc)[:3]), flush=True)
    np.save(f"drift_L{L}.npy", Dr)
