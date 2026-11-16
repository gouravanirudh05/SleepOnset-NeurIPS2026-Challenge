"""Add candidate groups to the shipped 7-group gated ensemble (paired bootstrap on OOF)."""
import sys
cands = sys.argv[1:]
sys.argv = sys.argv[:1]
exec(open("e1_structure.py").read().split("for arg in sys.argv[1:]:")[0])
base = "lat lat_d40 fine_phase fp_dev fp_postx fp_drop40 fp_l2".split()
def run(names):
    PO = np.mean([cells(n, "oof") for n in names], 0); PT = np.mean([cells(n, "test") for n in names], 0)
    return score(y, structured(PO, k, rec, p_oof), rec)[2], score(yt, structured(PT, kt, rect, p_test), rect)[2]
a0, b0 = run(base)
print(f"shipped 7 groups: OOF {a0.mean():.2f} | test {b0.mean():.2f}")
rng = np.random.default_rng(0)
for c in cands:
    names = base + c.split("+") if not c.startswith("only:") else c[5:].split("+")
    a, b = run(names); d = a - a0
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f"{c:45s} OOF {a.mean():.2f} (Δ {d.mean():+.2f} [{np.percentile(boot, 2.5):+.2f},{np.percentile(boot, 97.5):+.2f}]) | test {b.mean():.2f}")
