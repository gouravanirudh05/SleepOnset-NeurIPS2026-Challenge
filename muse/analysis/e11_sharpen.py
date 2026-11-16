"""Opposite of e10: amplify the change from the shifted previous posterior,
P'_k ~ P_k^(1+lam) / shift(P_{k-1})^lam (raw posteriors), and a global power on P."""
import sys
sys.argv = sys.argv[:1]
exec(open("e10_shift.py").read().split("base = ")[0])
def amplify(P, rr, lam):
    out = P.copy()
    for q in np.unique(rr):
        idx = np.flatnonzero(rr == q)
        for j, i in enumerate(idx[1:]):
            s = np.r_[P[idx[j]][1:], 0.0]; s = s / max(s.sum(), 1e-12)
            z = (1 + lam) * np.log(P[i] + 1e-12) - lam * np.log(s + 1e-12)
            z = np.clip(z - z.max(), -50, 0); c = np.exp(z) * (P[i] > 1e-9); out[i] = c / c.sum()
    return out
def power(P, g):
    Q = P ** g; return Q / Q.sum(1, keepdims=True)
base = "fp_reve fp_reve_s23 fp_reve_dev fp_reve_d40 lat_reve lat_reve_d40 fp_postx fp_l2 lat".split()
PO = np.mean([cells(n, "oof") for n in base], 0)
a0 = score(y, structured(PO, k, rec, p_oof), rec)[2]; print(f"base OOF {a0.mean():.2f}")
for lam in (0.1, 0.25, 0.5):
    a = score(y, structured(amplify(PO, rec, lam), k, rec, p_oof), rec)[2]; print(f"  amplify {lam}: OOF {a.mean():.2f} (Δ {(a - a0).mean():+.2f})", flush=True)
for g in (0.8, 1.2, 1.5):
    a = score(y, structured(power(PO, g), k, rec, p_oof), rec)[2]; print(f"  power {g}: OOF {a.mean():.2f} (Δ {(a - a0).mean():+.2f})", flush=True)
