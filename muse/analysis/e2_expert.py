"""Main ensemble for on-grid recordings + a trimmed-recording expert (trained
with synthetic crops) mixed in through the trim gate:
P = P(on-grid) * P_main + P(trimmed) * restrict(P_expert, 180-300 windows)."""
import sys
sys.argv, groups = sys.argv[:1], sys.argv[1:]
exec(open("e1_structure.py").read().split("for arg in sys.argv[1:]:")[0])
main = "lat+lat_d40+fine_phase+fp_dev+fp_postx+fp_drop40+fp_l2".split("+")
PO = np.mean([cells(n, "oof") for n in main], 0); PT = np.mean([cells(n, "test") for n in main], 0)
def mix(P, E, kk, rr, p_grid):
    out = np.empty(len(kk))
    for j, q in enumerate(np.unique(rr)):
        m = rr == q; km = kk[m]
        Ntot = km[:, None] + 1 + np.round(CELL_VALUES[None, :] / 5)
        Pm = p_grid[j] * P[m] + (1 - p_grid[j]) * restrict(E[m], (Ntot >= 180) & (Ntot <= 300))
        out[m] = decode(Pm, km, CELL_VALUES)
    return out
base_a = score(y, structured(PO, k, rec, p_oof), rec)[2]
for g in groups:
    ns = g.split("+")
    EO = np.mean([cells(n, "oof") for n in ns], 0); ET = np.mean([cells(n, "test") for n in ns], 0)
    a = score(y, mix(PO, EO, k, rec, p_oof), rec)[2]; b = score(yt, mix(PT, ET, kt, rect, p_test), rect)[2]
    d = a - base_a; rng = np.random.default_rng(0)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f"expert {g:24s} OOF {a.mean():6.2f} (on {a[grid].mean():5.2f} off {a[~grid].mean():5.2f}; Δ {d.mean():+.2f} [{np.percentile(boot, 2.5):+.2f},{np.percentile(boot, 97.5):+.2f}]) | test {b.mean():6.2f} (on {b[grid_te].mean():5.2f} off {b[~grid_te].mean():5.2f})")
print("baseline (shipped): OOF %.2f" % base_a.mean())
