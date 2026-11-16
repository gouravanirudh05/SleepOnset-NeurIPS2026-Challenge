"""Trim detector classifiers on the recordings the device-start rule leaves open (participant folds)."""
import os, sys
sys.path.insert(0, "/home/gourav-anirudh/Desktop/Sleep/Sleep_Onset/muse")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import start_features_v2, device_start
from mlib import load
C = np.load("g_cache.npz")
W = [load(s)["sig"][:, o:o + 640].astype(np.float64) for s in ("train", "val") for o in load(s)["rec_off"]]
F = np.stack([start_features_v2(w, 128.0) for w in W]); Z = np.array([device_start(w) for w in W])
g, subj = C["grid"], C["subj"]
np.savez("detect_feats.npz", F=F, Z=Z)
open_ = ~Z
print("open recordings:", open_.sum(), "on-grid among them:", g[open_].sum())
models = {
    "LR C=1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
    "LR C=0.3": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000)),
    "HGB d2": lambda: HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=200, min_samples_leaf=8),
    "RF 500": lambda: RandomForestClassifier(500, min_samples_leaf=2, random_state=0),
    "ET 500": lambda: ExtraTreesClassifier(500, min_samples_leaf=2, random_state=0),
}
P = {}
for nm, mk in models.items():
    p = np.zeros(len(g))
    for tr, te in GroupKFold(5).split(F, groups=subj):
        trn = tr[open_[tr]]
        p[te] = mk().fit(F[trn], g[trn]).predict_proba(F[te])[:, 1]
    p[Z] = 1.0; P[nm] = p
    po = np.clip(p[open_], 1e-4, 1 - 1e-4)
    print(f"{nm:10s} open-subset AUC {roc_auc_score(g[open_], po):.4f} LL {log_loss(g[open_], po):.3f} "
          f"| errors at 0.5: {((po > 0.5) != g[open_]).sum()}", flush=True)
P["LR+RF avg"] = (P["LR C=1"] + P["RF 500"]) / 2
P["LR+ET avg"] = (P["LR C=1"] + P["ET 500"]) / 2
for nm in ("LR+RF avg", "LR+ET avg"):
    po = np.clip(P[nm][open_], 1e-4, 1 - 1e-4)
    print(f"{nm:10s} open-subset AUC {roc_auc_score(g[open_], po):.4f} LL {log_loss(g[open_], po):.3f}")
np.savez("detect_oof.npz", **{k.replace(' ', '_').replace('=', '').replace('+', '_'): v for k, v in P.items()})
