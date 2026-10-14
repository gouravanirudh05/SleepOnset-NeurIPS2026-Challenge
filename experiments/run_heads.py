"""Compare heads on cached features. Usage: run_heads.py spec|reve|both"""
import sys, time, numpy as np, sleepkit as sk
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

A = sys.argv[2] if len(sys.argv) > 2 else "/home/gourav-anirudh/Desktop/NeurIPS/data/arrays/"
kind = sys.argv[1]

def load(s):
    parts = []
    if kind in ("spec", "both"):
        parts.append(sk.flatten_channels(np.load(A + f"spec_{s}.npy")))
    if kind in ("reve", "both"):
        r = np.load(A + f"reve_{s}.npy").astype(np.float32)   # (N,C,P,D)
        parts.append(np.concatenate([r.mean((1, 2)), r.std(2).mean(1)], -1))
    return np.concatenate(parts, -1), np.load(A + f"{s}.npz")["y"]

(Xtr, ytr), (Xva, yva), (Xte, yte) = load("train"), load("val"), load("test")
print(kind, Xtr.shape)
vals = sk.class_values(ytr); ctr = sk.to_class(ytr)
wb, ws = sk.metric_weights(ytr), sk.metric_weights(ytr, sk.SEVERITY)

def report(name, pva, pte, sev_va=None, sev_te=None):
    sev_va = pva if sev_va is None else sev_va
    sev_te = pte if sev_te is None else sev_te
    print(f"{name:34s} val bMAE {sk.bmae(yva,pva):6.1f} | test bMAE {sk.bmae(yte,pte):6.1f} "
          f"W-bMAE {sk.bmae(yte,sev_te,sk.SEVERITY):6.1f} | test per-bin {sk.per_bin(yte,pte)}", flush=True)

prior = np.bincount(ctr, minlength=len(vals)) / len(ctr)
P = lambda n: np.tile(prior, (n, 1))
report("constant (prior, decoded)", sk.decode(P(len(yva)), vals, wb), sk.decode(P(len(yte)), vals, wb),
       None, sk.decode(P(len(yte)), vals, ws))

t = time.time()
reg = HistGradientBoostingRegressor(loss="absolute_error", max_iter=400, learning_rate=0.05,
                                    max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
reg.fit(Xtr, ytr, sample_weight=sk.sample_weights(ytr))
report(f"HGB-L1 regressor, bin-balanced", reg.predict(Xva).clip(0, 600), reg.predict(Xte).clip(0, 600))
reg.fit(Xtr, ytr, sample_weight=sk.sample_weights(ytr, sk.SEVERITY))
print(f"{'  ...severity-weighted fit':34s} test W-bMAE {sk.bmae(yte, reg.predict(Xte).clip(0,600), sk.SEVERITY):6.1f}  ({time.time()-t:.0f}s)")

for name, clf in [
    ("LogReg classifier", make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))),
    ("HGB classifier", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                     l2_regularization=1.0, early_stopping=True, random_state=0)),
]:
    t = time.time(); clf.fit(Xtr, ctr)
    pv, pt = clf.predict_proba(Xva), clf.predict_proba(Xte)
    report(f"{name} + decode", sk.decode(pv, vals, wb), sk.decode(pt, vals, wb), None, sk.decode(pt, vals, ws))
    print(f"{'':34s} ({time.time()-t:.0f}s)")
    np.save(A + f"proba_{kind}_{name.split()[0]}_val.npy", pv); np.save(A + f"proba_{kind}_{name.split()[0]}_test.npy", pt)
