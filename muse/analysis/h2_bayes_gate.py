"""Bayes-consistent trim gate: split the GRU posterior into on-grid / trimmed components using
recording-length priors (h_grid, h_trim) relative to the training mixture h_all, and update the
gate weight with each component's evidence. Compared with g_lib.gate on the SD11 ensemble."""
import sys
from g_lib import *
SD11 = SD9 + ["fp_reve_dev_sd_mir", "lat_reve_dev_sd_mir"]
names = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else SD11
_, first = np.unique(rec, return_index=True)
Nrec = np.bincount(ri)
n = np.arange(400)
def smooth(cnt, s):
    if s == 0: return cnt.astype(float)
    K = np.exp(-0.5 * (np.arange(-4 * s, 4 * s + 1) / s) ** 2)
    return np.convolve(cnt, K / K.sum(), "same")
hg_raw = np.bincount(Nrec[grid], minlength=400)[:400].astype(float)
ht_raw = np.bincount(Nrec[~grid], minlength=400)[:400].astype(float)
def priors(sg, uniform_trim=True):
    hg = smooth(hg_raw, sg) + 1e-3
    ht = ((n >= 180) & (n <= 300)).astype(float) * ht_raw.sum() / 121 if uniform_trim else smooth(ht_raw, sg) + 1e-6
    ha = hg + ht
    return hg / hg.sum(), ht / ht.sum(), ha / ha.sum()
def bgate(P, kk, q, hg, ht, ha, a=1.0, evid=True, cg=1.0):
    Nt = np.clip(kk[:, None] + 1 + np.arange(N_CELLS)[None, :], 0, 399)
    L = P / ha[Nt]
    G = L * hg[Nt] ** cg * ha[Nt] ** (1 - cg); T = L * ht[Nt] ** a * ha[Nt] ** (1 - a)
    zg, zt = G.sum(1, keepdims=True), T.sum(1, keepdims=True)
    if evid:
        # posterior grid weight: prior q times evidence ratio
        wg = q[:, None] * zg / (q[:, None] * zg + (1 - q[:, None]) * zt + 1e-30)
    else:
        wg = q[:, None]
    Tn = np.where(zt > 0, T / np.maximum(zt, 1e-30), P)
    return wg * G / np.maximum(zg, 1e-30) + (1 - wg) * Tn
def sc(Pg, split):
    kk, yy, rr = (k, y, rec) if split == "oof" else (kt, yt, rect)
    return score(yy, decode(Pg, kk, CELL_VALUES), rr)[2]
P = pool(names, "oof"); Pt = pool(names, "test")
q, qt = p_oof[ri], p_test[ri_t]
base = per_rec(P); base_t = per_rec(Pt, "test")
print(f"base gate: OOF {base.mean():.3f}  test {base_t.mean():.3f}  (grid {base[grid].mean():.2f} trim {base[~grid].mean():.2f})", flush=True)
for sg in (5, 10, 20):
    hg, ht, ha = priors(sg)
    for a, cg, ev in ((1, 1, True), (1, 1, False), (1, 0, True), (0, 1, True), (0.5, 0.5, True)):
        r = sc(bgate(P, k, q, hg, ht, ha, a, ev, cg), "oof")
        d = r - base; lo, hi = boot_ci(d)
        rt = sc(bgate(Pt, kt, qt, hg, ht, ha, a, ev, cg), "test")
        print(f"sg{sg} a{a} cg{cg} ev{int(ev)}: OOF {r.mean():.3f} d {d.mean():+.3f} [{lo:+.2f},{hi:+.2f}] "
              f"grid {r[grid].mean():.2f} trim {r[~grid].mean():.2f} | test {rt.mean():.3f}", flush=True)
