"""Ensemble hill-climb under gate v2, honest: select on one participant half, score on the other.
Start: sd11. Moves: add any candidate (repeats allowed = more weight) or drop a member."""
import sys
import g_lib
from g_lib import *
SD11 = SD9 + ["fp_reve_dev_sd_mir", "lat_reve_dev_sd_mir"]
names = sorted(p.name[4:-4] for p in O.glob("oof_*.npy"))
cand = sorted(set([n for n in names if ("sd" in n and "reve" in n) or n.startswith(("fp_r", "lat_r"))] + SHIPPED + SD11))
cand = [n for n in cand if (O / f"test_{n}.npy").exists()]
print(len(cand), "candidates", flush=True)
OO = {n: cells(n, "oof").astype(np.float16) for n in cand}
subj = C["subj"]; us = np.unique(subj)
half = set(np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0).permutation(us)[: len(us) // 2])
H = np.array([s in half for s in subj])
def ev(S):
    P = 0
    for n in S: P = P + OO[n].astype(np.float32)
    return per_rec(P / len(S))
def climb(mask, S, steps=6):
    cur = ev(S); print(f"  start sel {cur[mask].mean():.2f} other {cur[~mask].mean():.2f} all {cur.mean():.2f}", flush=True)
    for st in range(steps):
        moves = [("+", c) for c in cand] + [("-", m) for m in sorted(set(S))]
        best = None
        for op, c in moves:
            S2 = S + [c] if op == "+" else [x for i, x in enumerate(S) if i != S.index(c)]
            r = ev(S2)
            if best is None or r[mask].mean() < best[0][mask].mean(): best = (r, S2, op + c)
        if best[0][mask].mean() >= cur[mask].mean() - 1e-3:
            print("  converged", flush=True); break
        cur, S = best[0], best[1]
        print(f"  step {st} {best[2]:30s} sel {cur[mask].mean():.2f} other {cur[~mask].mean():.2f} all {cur.mean():.2f}", flush=True)
    return S
for nm, m in (("A", H), ("B", ~H)):
    print(f"select on half {nm}", flush=True)
    S = climb(m, list(SD11))
    print("  final:", S, flush=True)
