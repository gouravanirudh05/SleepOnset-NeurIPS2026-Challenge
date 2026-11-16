"""Does the trim detector improve with more windows (settling curve over 5-30 s)?"""
import sys; sys.path.insert(0, "/home/gourav-anirudh/Desktop/Sleep/Sleep_Onset/muse")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, log_loss
from features import start_features
from mlib import load, structure
def multi(sig, o, n, nwin):
    """start features of window 0 + per-window DC mean / log std of windows 1..nwin-1."""
    f = [start_features(sig[:, o:o + 640], 128.0)]
    for j in range(1, nwin):
        w = sig[:, o + min(j, n - 1) * 640:o + (min(j, n - 1) + 1) * 640].astype(float)
        f.append(np.r_[np.sign(w.mean(1)) * np.log1p(np.abs(w.mean(1))), np.log(w.std(1) + 1e-3)])
    return np.concatenate(f)
rows = {}
for s in ("train", "val", "test"):
    d = load(s); rec, k, N, r = structure(d)
    rows[s] = (d, np.array([np.isclose(r[rec == i][-1], 0) for i in range(len(d["rec_n"]))]), d["rec_subject"])
for nwin in (1, 2, 3, 6):
    X = {s: np.stack([multi(rows[s][0]["sig"], o, n, nwin) for o, n in zip(rows[s][0]["rec_off"], rows[s][0]["rec_n"])]) for s in rows}
    Xtv, Ytv, Gtv = np.concatenate([X["train"], X["val"]]), np.r_[rows["train"][1], rows["val"][1]], np.r_[rows["train"][2], rows["val"][2]]
    p = np.zeros(len(Ytv))
    for tr, te in GroupKFold(5).split(Xtv, groups=Gtv):
        mu, sd = Xtv[tr].mean(0), Xtv[tr].std(0) + 1e-6
        p[te] = LogisticRegression(C=0.1, max_iter=5000).fit((Xtv[tr] - mu) / sd, Ytv[tr]).predict_proba((Xtv[te] - mu) / sd)[:, 1]
    mu, sd = Xtv.mean(0), Xtv.std(0) + 1e-6
    pt = LogisticRegression(C=0.1, max_iter=5000).fit((Xtv - mu) / sd, Ytv).predict_proba((X["test"] - mu) / sd)[:, 1]
    print(f"first {nwin} window(s): OOF AUC {roc_auc_score(Ytv, p):.3f} logloss {log_loss(Ytv, np.clip(p, 1e-4, 1 - 1e-4)):.3f} errors {np.sum((p > 0.5) != Ytv):2d} | test errors {np.sum((pt > 0.5) != rows['test'][1])}")
