"""Look for device-time-locked periodic artifacts in device-start (on-grid) recordings."""
import sys
sys.path.insert(0, "/home/gourav-anirudh/Desktop/Sleep/Sleep_Onset/muse")
import numpy as np
from mlib import load
d = load("train")
sig, off, n = d["sig"], d["rec_off"], d["rec_n"]
print(sig.dtype, sig.shape)
st = []
for o, m in zip(off, n):
    x = sig[:, o:o + m * 640].astype(np.float64)
    st.append(x)
# exact repeats / NaN / zero patterns
x = st[0]
print("nan frac", np.isnan(x).mean(), "exact repeat frac", (np.diff(x, axis=1) == 0).mean())
dx = np.diff(x, axis=1)
rep = np.flatnonzero((dx == 0).all(0))
print("all-ch repeat idx (first 40)", rep[:40], "diffs", np.diff(rep)[:40])
for P in (6, 12, 128, 640, 3840):
    acc = np.zeros(P); cnt = np.zeros(P)
    for x in st[:150]:
        if not x[:, 0].any() and False: continue
        if np.isnan(x).any(): x = np.nan_to_num(x)
        e = np.abs(np.diff(x, axis=1)).mean(0)
        e = e / (np.median(e) + 1e-9)
        L = len(e) // P * P
        acc += np.minimum(e[:L], 20).reshape(-1, P).sum(0); cnt += L // P
    prof = acc / cnt
    z = (prof - prof.mean()) / prof.std()
    print(f"P={P}: max z {z.max():.1f} at {z.argmax()}, min z {z.min():.1f} at {z.argmin()}; top5 {np.argsort(-z)[:5]}")
