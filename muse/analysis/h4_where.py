from g_lib import *
from mlib import window_weight
SD11 = SD9 + ["fp_reve_dev_sd_mir", "lat_reve_dev_sd_mir"]
P = pool(SD11, "oof")
pred = decode(gate(P, k, p_oof[ri]), k, CELL_VALUES)
per = score(y, pred, rec)[2]
N = np.bincount(ri)
o = np.argsort(-per)
print("mean", per.mean(), "top-25 share of total", per[o[:25]].sum() / per.sum(), "top-50", per[o[:50]].sum()/per.sum())
for nb in [(0, 30), (30, 60), (60, 120), (120, 180), (180, 240), (240, 361)]:
    m = (N >= nb[0]) & (N < nb[1])
    print(f"N in {nb}: n={m.sum():3d} grid={grid[m].mean():.2f} mean={per[m].mean():6.2f} contrib={per[m].sum()/len(per):5.2f}")
# per window: error by elapsed and true
w = window_weight(y, N[ri])
e = np.abs(pred - y)
for kb in [(0, 12), (12, 36), (36, 72), (72, 144), (144, 400)]:
    m = (k >= kb[0]) & (k < kb[1])
    print(f"k in {kb}: contrib {(w*e)[m].sum()/len(per):.2f}  bias {np.average((pred-y)[m], weights=w[m]):+.1f}")
for b in range(4):
    m = bin_of(y) == b
    print(f"bin {b}: contrib {(w*e)[m].sum()/len(per):.2f} bias {np.average((pred-y)[m], weights=w[m]):+.1f}")
