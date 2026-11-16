"""Lattice projection only for certain device starts (zero first sample, q == 1)."""
from g_lib import *
SD11 = SD9 + ["fp_reve_dev_sd_mir", "lat_reve_dev_sd_mir"]
P, Pt = pool(SD11, "oof"), pool(SD11, "test")
def snap(P, kk, q, mode, lam=1.0):
    j = np.arange(N_CELLS)[None, :]
    ph = (j + kk[:, None] + 1) % 6          # 0 on lattice
    if mode == "mask":
        R = P * (ph == 0)
    else:                                   # move each cell's mass to nearest lattice cell
        d = np.where(ph <= 3, -ph, 6 - ph)  # offset to nearest lattice cell
        tgt = np.clip(j + d, 0, N_CELLS - 1)
        R = np.zeros_like(P)
        rows = np.repeat(np.arange(len(P)), N_CELLS)
        np.add.at(R, (rows, tgt.ravel()), P.ravel())
        R = R * (ph == 0)
    R = R / np.maximum(R.sum(1, keepdims=True), 1e-12)
    sel = (q >= 1.0)[:, None]
    return np.where(sel, lam * R + (1 - lam) * P, P)
def run(Pg, split):
    kk, qq, yy, rr = (k, p_oof[ri], y, rec) if split == "oof" else (kt, p_test[ri_t], yt, rect)
    return score(yy, decode(gate(Pg, kk, qq), kk, CELL_VALUES), rr)[2]
base, bt = run(P, "oof"), run(Pt, "test")
ds = p_oof >= 1
print(f"base {base.mean():.3f} test {bt.mean():.3f}; device-start recs {ds.sum()} (their mean {base[ds].mean():.2f})")
for mode in ("mask", "move"):
    for lam in (1.0, 0.5):
        r = run(snap(P, k, p_oof[ri], mode, lam), "oof"); rt = run(snap(Pt, kt, p_test[ri_t], mode, lam), "test")
        d = r - base; lo, hi = boot_ci(d)
        print(f"{mode} lam {lam}: {r.mean():.3f} d {d.mean():+.3f} [{lo:+.2f},{hi:+.2f}] dev-start {r[ds].mean():.2f} | test {rt.mean():.3f}", flush=True)
