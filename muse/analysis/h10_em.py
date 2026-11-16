"""Mixture weights by EM on the true-cell likelihood (gated posteriors), fitted on one participant
half and scored (W-bMAE) on the other; candidates = SD11 + all stack-drop REVE runs."""
from g_lib import *
from mlib import window_weight
SD11 = SD9 + ["fp_reve_dev_sd_mir", "lat_reve_dev_sd_mir"]
names = sorted(p.name[4:-4] for p in O.glob("oof_*.npy"))
cand = sorted(set([n for n in names if ("sd" in n and "reve" in n) or n.startswith(("fp_r", "lat_r"))] + SHIPPED + SD11))
cand = [n for n in cand if (O / f"test_{n}.npy").exists() and n not in ("abs_rdsm", "absb_rdsm")]
q = p_oof[ri]
cell = np.clip(np.floor(np.load(O.parent / "muse_cv" / "oof_fp_reve.npy", mmap_mode="r").shape[0] * 0 + 0), 0, 0)  # placeholder
# true cell from uncapped r: rebuild from y and recording lengths
N = np.bincount(ri); _, first = np.unique(rec, return_index=True)
last = np.r_[first[1:], len(y)] - 1
r_unc = y[last][ri] + 5.0 * (N[ri] - 1 - k)
cell = np.clip(np.floor(r_unc / 5.0).astype(int), 0, N_CELLS - 1)
L = np.stack([gate(cells(n, "oof"), k, q)[np.arange(len(k)), cell] for n in cand], 1)  # (n_win, M)
L = np.maximum(L, 1e-9)
print(len(cand), "candidates; L shape", L.shape, flush=True)
ww_metric = window_weight(y, N[ri])
subj = C["subj"]; us = np.unique(subj)
def em(mask_w, wt, iters=300):
    w = np.ones(L.shape[1]) / L.shape[1]
    Lm, t = L[mask_w], wt[mask_w] / wt[mask_w].sum()
    for _ in range(iters):
        R = Lm * w; R /= R.sum(1, keepdims=True)
        w = (R * t[:, None]).sum(0)
    return w
base = per_rec(pool(SD11, "oof"))
for seed in (0, 1):
    half = set(np.random.default_rng(seed).permutation(us)[: len(us) // 2])
    Hr = np.array([s in half for s in subj]); Hw = Hr[ri]
    for wname, wt in (("uniform", np.ones(len(k))), ("metric", ww_metric)):
        for fit, ev in ((Hw, ~Hr), (~Hw, Hr)):
            w = em(fit, wt)
            P = sum(w[i] * cells(n, "oof") for i, n in enumerate(cand) if w[i] > 1e-3)
            r = per_rec(P)
            top = sorted(zip(w, cand), reverse=True)[:6]
            print(f"seed {seed} {wname}: held-out half {r[ev].mean():.3f} vs SD11 {base[ev].mean():.3f} "
                  f"(d {r[ev].mean() - base[ev].mean():+.3f}); top {[(n, round(float(x), 2)) for x, n in top]}", flush=True)
