"""Bayesian gate: swap the training prior over recording length N for branch-specific priors.
P_on  ∝ P_x * (prior_on(N) / prior_all(N))**a_on
P_off ∝ P_x * (prior_trim(N) / prior_all(N))**a_off  (prior_trim: uniform 182-299 or KDE of trimmed recordings)
P = q * P_on + (1 - q) * P_off; the shipped gate is a_on = 0, a_off = 0 with a hard 180-300 restriction."""
import g_lib
from g_lib import *
Nrec = np.bincount(ri)
Ng = np.arange(1, 400)
def kde(Ns, h=8.0):
    p = np.exp(-0.5 * ((Ng[:, None] - np.asarray(Ns, float)[None]) / h) ** 2).sum(1)
    return p / p.sum()
p_all, p_on, p_tr = kde(Nrec), kde(Nrec[grid]), kde(Nrec[~grid])
uni = ((Ng >= 182) & (Ng <= 299)).astype(float); uni /= uni.sum()
def branch(P, kk, ratio, a, hard):
    Ntot = np.clip(kk[:, None] + 1 + np.arange(N_CELLS)[None, :], 1, len(Ng))
    R = P * (ratio[Ntot - 1] ** a if a else 1.0)
    if hard: R = R * ((Ntot >= 180) & (Ntot <= 300))
    z = R.sum(1, keepdims=True)
    return np.where(z > 0, R / np.maximum(z, 1e-12), P)
def run(P, split, a_on, a_off, trim_prior, hard):
    kk, q, yy, rr = (k, g_lib.p_oof[ri], y, rec) if split == "oof" else (kt, g_lib.p_test[ri_t], yt, rect)
    Pon = branch(P, kk, p_on / np.maximum(p_all, 1e-12), a_on, False)
    Poff = branch(P, kk, (uni if trim_prior == "uni" else p_tr) / np.maximum(p_all, 1e-12), a_off, hard)
    Pm = q[:, None] * Pon + (1 - q[:, None]) * Poff
    return score(yy, decode(Pm, kk, CELL_VALUES), rr)[2]
for nm, G in (("sd9", SD9),):
    Po, Pt = pool(G, "oof"), pool(G, "test")
    a0, b0 = run(Po, "oof", 0, 0, "uni", True), run(Pt, "test", 0, 0, "uni", True)
    print(f"{nm} shipped-style gate v2: OOF {a0.mean():.2f} (on {a0[grid].mean():.2f} off {a0[~grid].mean():.2f}) test {b0.mean():.2f}", flush=True)
    for a_on, a_off, tp, hard in ((0, 1, "uni", True), (0, 0.5, "uni", True), (0, 1, "kde", True), (0, 1, "kde", False),
                                  (1, 0, "uni", True), (0.5, 0, "uni", True), (1, 1, "uni", True), (1, 1, "kde", False)):
        a, b = run(Po, "oof", a_on, a_off, tp, hard), run(Pt, "test", a_on, a_off, tp, hard); lo, hi = boot_ci(a - a0)
        print(f"  a_on {a_on} a_off {a_off} trim prior {tp} hard {hard}: OOF {a.mean():.2f} (Δ {a.mean()-a0.mean():+.2f} [{lo:+.2f},{hi:+.2f}]) "
              f"on {a[grid].mean():.2f} off {a[~grid].mean():.2f} | test {b.mean():.2f}", flush=True)
