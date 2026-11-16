"""Fast ensemble evaluation on cached CV posteriors (vectorised e1_structure.py); GATE=v1|v2 picks the trim detector.

Needs g_cache.npz from g1_cache.py.
"""
import os, sys
os.environ["SLEEP_CLASSES"] = "fine"
sys.path.insert(0, "/home/gourav-anirudh/Desktop/Sleep/Sleep_Onset/muse")
from pathlib import Path
import numpy as np
from mlib import CELL_VALUES, N_CELLS, EDGES_FINE, decode, score

HERE = Path(__file__).resolve().parent
O = HERE.parent
C = dict(np.load(HERE / "g_cache.npz"))
GATE = os.environ.get("GATE", "v2")
y, k, rec, yt, kt, rect = C["y"], C["k"], C["rec"], C["yt"], C["kt"], C["rect"]
grid, grid_te = C["grid"], C["grid_te"]
p_oof, p_test = C[f"p_oof_{GATE}"].copy(), C[f"p_test_{GATE}"].copy()
ri = np.unique(rec, return_inverse=True)[1]
ri_t = np.unique(rect, return_inverse=True)[1]
EC = np.array([0, 10, 20, 30, 40, 55, 70, 90, 120, 160, 200, 250, 300, 375, 450, 525, 600, 750, 900, 1100, 1350, 1801.0])


def S(E):
    c = np.clip(np.digitize(CELL_VALUES + 2.5, E[1:-1]), 0, len(E) - 2)
    M = np.zeros((len(E) - 1, N_CELLS)); M[c, np.arange(N_CELLS)] = 1
    return (M / M.sum(1, keepdims=True)).astype(np.float32)


SF, SC = S(EDGES_FINE), S(EC)


def cells(n, split):
    p = np.load(O / f"{'oof' if split == 'oof' else 'test'}_{n}.npy").astype(np.float32)
    return p if p.shape[1] == N_CELLS else p @ (SF if p.shape[1] == len(EDGES_FINE) - 1 else SC)


def gate(P, kk, q):
    """q * P + (1 - q) * P restricted to 180-300-window recordings (q = P(on-grid) per window)."""
    Ntot = kk[:, None] + 1 + np.arange(N_CELLS)[None, :]
    R = P * ((Ntot >= 180) & (Ntot <= 300))
    z = R.sum(1, keepdims=True)
    R = np.where(z > 0, R / np.maximum(z, 1e-12), P)
    return q[:, None] * P + (1 - q[:, None]) * R


def per_rec(P, split="oof"):
    kk, q, yy, rr = (k, p_oof[ri], y, rec) if split == "oof" else (kt, p_test[ri_t], yt, rect)
    return score(yy, decode(gate(P, kk, q), kk, CELL_VALUES), rr)[2]


def pool(names, split):
    P = 0
    for n in names:
        P = P + cells(n, split)
    return P / len(names)


def boot_ci(d, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


SHIPPED = "fp_reve fp_reve_s23 fp_reve_dev fp_reve_d40 lat_reve lat_reve_d40 fp_postx fp_l2 lat".split()
SD9 = ("fp_reve_sd50_pd30 fp_reve_sd50_s23 fp_reve_dev_sd50_pd30 fp_reve_d40_sd50 lat_reve_sd50_pd30 "
       "lat_reve_d40_sd50 fp_postx fp_l2 lat").split()
