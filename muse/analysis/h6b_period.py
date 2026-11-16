import sys
sys.path.insert(0, "/home/gourav-anirudh/Desktop/Sleep/Sleep_Onset/muse")
import numpy as np
from mlib import load
d = load("train")
sig, off, n = d["sig"], d["rec_off"], d["rec_n"]
y = d["y"]; last = np.cumsum(n) - 1
grid = np.abs(y[last]) < 1e-3
SK = 3840
for name, sel in (("grid", np.flatnonzero(grid)[:200]), ("trim", np.flatnonzero(~grid))):
    for P in (640, 1280, 3840, 7680):
        acc = np.zeros(P); acc2 = np.zeros(P); cnt = 0
        for i in sel:
            x = np.nan_to_num(sig[:, off[i] + SK: off[i] + n[i] * 640].astype(np.float64))
            e = np.abs(np.diff(x, axis=1)).mean(0); e = np.minimum(e / (np.median(e) + 1e-9), 20)
            L = len(e) // P * P
            if L == 0: continue
            # phase relative to device start: sample index (SK + 1 + j)
            ph = (SK + 1 + np.arange(L)) % P
            acc += np.bincount(ph, e[:L], P); cnt += L // P
        prof = acc / cnt; z = (prof - prof.mean()) / prof.std()
        print(f"{name} P={P}: max z {z.max():.1f} at {z.argmax()}, min z {z.min():.1f}; top5 {np.argsort(-z)[:5]}")
