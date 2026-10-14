"""Average class distributions of cached models; pick weights on val."""
import itertools, sys, numpy as np, sleepkit as sk
A = "/home/gourav-anirudh/Desktop/NeurIPS/data/arrays/"
names = sys.argv[1:]
ytr, yva, yte = (np.load(A + f"{s}.npz")["y"] for s in ("train", "val", "test"))
vals = sk.class_values(ytr); wb, ws = sk.metric_weights(ytr), sk.metric_weights(ytr, sk.SEVERITY)
PV = [np.load(A + f"proba_{n}_val.npy") for n in names]
PT = [np.load(A + f"proba_{n}_test.npy") for n in names]
for n, pv, pt in zip(names, PV, PT):
    print(f"{n:28s} val {sk.bmae(yva, sk.decode(pv, vals, wb)):6.1f} test {sk.bmae(yte, sk.decode(pt, vals, wb)):6.1f}")
grid = [w for w in itertools.product(range(0, 5), repeat=len(names)) if sum(w)]
res = []
for w in grid:
    w = np.array(w, float) / sum(w)
    pv = sum(wi * p for wi, p in zip(w, PV))
    res.append((sk.bmae(yva, sk.decode(pv, vals, wb)), tuple(w.round(2))))
res.sort()
for v, w in res[:3]:
    pt = sum(wi * p for wi, p in zip(w, PT))
    print(f"weights {w} val {v:6.1f} | test bMAE {sk.bmae(yte, sk.decode(pt, vals, wb)):6.1f} "
          f"W-bMAE {sk.bmae(yte, sk.decode(pt, vals, ws), sk.SEVERITY):6.1f} per-bin {sk.per_bin(yte, sk.decode(pt, vals, wb))}")
eq = sum(PT) / len(PT)
print(f"equal weights test bMAE {sk.bmae(yte, sk.decode(eq, vals, wb)):6.1f} "
      f"W-bMAE {sk.bmae(yte, sk.decode(eq, vals, ws), sk.SEVERITY):6.1f}")
