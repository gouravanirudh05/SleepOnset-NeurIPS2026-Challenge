"""Per-recording OOF error of the shipped ensemble by latency and grid status."""
import sys
sys.argv = sys.argv[:1]
exec(open("e1_structure.py").read().split("for arg in sys.argv[1:]:")[0])
base = "fp_reve fp_reve_s23 fp_reve_dev fp_reve_d40 lat_reve lat_reve_d40 fp_postx fp_l2 lat".split()
PO = np.mean([cells(n, "oof") for n in base], 0)
pred = structured(PO, k, rec, p_oof)
per = score(y, pred, rec)[2]
N = np.array([len(s_[1]) for s_ in seqs]); lat_min = N * 5 / 60
print(f"overall {per.mean():.2f}; share of total error from worst 10% recordings: {np.sort(per)[-50:].sum() / per.sum():.2f}")
for lo, hi in [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 25), (25, 31)]:
    m = (lat_min >= lo) & (lat_min < hi)
    print(f"latency {lo:2d}-{hi:2d} min: n {m.sum():3d} ({grid[m].mean()*100:3.0f}% on-grid)  W-bMAE {per[m].mean():6.2f}  share {per[m].sum() / per.sum():.2f}")
# what does a constant per-latency oracle look like: predictions as if the latency were known (upper bound of a perfect prior)
for nm, m in [("on-grid", grid), ("off-grid", ~grid)]:
    print(f"{nm}: n {m.sum()}, W-bMAE {per[m].mean():.2f}")
