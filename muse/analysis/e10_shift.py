"""Shift-and-smooth filtering of ensemble posteriors (causal): the remaining time
drops by exactly 5 s per window, so the previous filtered posterior shifted by one
cell (mass that would mean N2 already happened removed) is a prior for the next.
  P'_k  ~  P_k^(1-lam) * shift(P'_{k-1})^lam    (geometric)   or
  P'_k  =  (1-lam) P_k + lam shift(P'_{k-1})    (arithmetic)
    python e10_shift.py group+group ...
"""
import sys
args = sys.argv[1:]
sys.argv = sys.argv[:1]
exec(open("e1_structure.py").read().split("for arg in sys.argv[1:]:")[0])
def shift_smooth(P, kk, rr, lam, mode):
    out = P.copy()
    for q in np.unique(rr):
        idx = np.flatnonzero(rr == q)
        prev = None
        for i in idx:
            cur = P[i]
            if prev is not None:
                s = np.r_[prev[1:], 0.0]
                s = s / s.sum() if s.sum() > 0 else cur
                if mode == "geo":
                    z = (1 - lam) * np.log(cur + 1e-12) + lam * np.log(s + 1e-12)
                    cur = np.exp(z - z.max()); cur /= cur.sum()
                else:
                    cur = (1 - lam) * cur + lam * s
            out[i] = cur
            prev = cur
    return out
base = "fp_reve fp_reve_s23 fp_reve_dev fp_reve_d40 lat_reve lat_reve_d40 fp_postx fp_l2 lat".split()
rng = np.random.default_rng(0)
for arg in args or ["+".join(base)]:
    ns = arg.split("+")
    PO = np.mean([cells(n, "oof") for n in ns], 0); PT = np.mean([cells(n, "test") for n in ns], 0)
    a0 = score(y, structured(PO, k, rec, p_oof), rec)[2]; b0 = score(yt, structured(PT, kt, rect, p_test), rect)[2]
    print(f"{len(ns)} groups: OOF {a0.mean():.2f} | test {b0.mean():.2f}", flush=True)
    for mode in ("geo", "ari"):
        for lam in (0.3, 0.5, 0.7, 0.85):
            a = score(y, structured(shift_smooth(PO, k, rec, lam, mode), k, rec, p_oof), rec)[2]
            b = score(yt, structured(shift_smooth(PT, kt, rect, lam, mode), kt, rect, p_test), rect)[2]
            d = a - a0; boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
            print(f"   {mode} lam {lam}: OOF {a.mean():.2f} (Δ {d.mean():+.2f} [{np.percentile(boot, 2.5):+.2f},{np.percentile(boot, 97.5):+.2f}]) | test {b.mean():.2f}", flush=True)
