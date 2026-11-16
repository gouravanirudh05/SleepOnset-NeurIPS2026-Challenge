"""Structure of trimmed (off-grid) recordings: total windows N and r at k=0."""
from g_lib import *
_, first = np.unique(rec, return_index=True)
N = np.bincount(ri)
r0 = y[first]  # capped
# uncapped r0 = 5*(N-1)+ y_last
last = np.r_[first[1:], len(y)] - 1
ylast = y[last]
print("trimmed n", (~grid).sum(), "grid", grid.sum())
for g in (False, True):
    m = grid == g
    print("grid" if g else "trim", "N pct", np.percentile(N[m], [0, 5, 25, 50, 75, 95, 100]).round(1))
    print("   ylast", np.unique(np.round(ylast[m], 1))[:20], "...")
print("trim N sorted", np.sort(N[~grid]))
print("trim ylast", np.round(ylast[~grid], 2))
# test
_, ft = np.unique(rect, return_index=True); Nt = np.bincount(ri_t)
print("test trim N", np.sort(Nt[~grid_te]), "test grid N pct", np.percentile(Nt[grid_te], [0, 50, 100]))
