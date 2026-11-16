"""Pooling alternatives for SD11: linear vs log (geometric) vs mixture, and power on the pooled posterior."""
from g_lib import *
SD11 = SD9 + ["fp_reve_dev_sd_mir", "lat_reve_dev_sd_mir"]
OO = [cells(n, "oof") for n in SD11]
TT = [cells(n, "test") for n in SD11]
def lin(L): return sum(L) / len(L)
def geo(L, eps=1e-6):
    S = sum(np.log(p + eps) for p in L) / len(L)
    S -= S.max(1, keepdims=True); E = np.exp(S); return E / E.sum(1, keepdims=True)
base = per_rec(lin(OO)); bt = per_rec(lin(TT), "test")
print(f"linear: OOF {base.mean():.3f} test {bt.mean():.3f}", flush=True)
G, Gt = geo(OO), geo(TT)
for lam in (1.0, 0.5, 0.25):
    for eps in (1e-6,):
        P = lam * G + (1 - lam) * lin(OO); Pt = lam * Gt + (1 - lam) * lin(TT)
        r = per_rec(P); d = r - base; lo, hi = boot_ci(d)
        print(f"geo lam {lam}: OOF {r.mean():.3f} d {d.mean():+.3f} [{lo:+.2f},{hi:+.2f}] test {per_rec(Pt,'test').mean():.3f}", flush=True)
# NLL of true cell, per member and pooled
cell = np.clip(np.round(np.where(y < 600, y, y) / 5).astype(int), 0, N_CELLS - 1)
