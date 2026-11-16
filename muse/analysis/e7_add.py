"""Add candidate groups to the shipped 9-group REVE ensemble (muse_reve_tv; paired bootstrap on OOF)."""
import sys
cands = sys.argv[1:]
sys.argv = sys.argv[:1]
exec(open("e1_structure.py").read().split("for arg in sys.argv[1:]:")[0])
base = "fp_reve fp_reve_s23 fp_reve_dev fp_reve_d40 lat_reve lat_reve_d40 fp_postx fp_l2 lat".split()
def run(names):
    PO = np.mean([cells(n, "oof") for n in names], 0); PT = np.mean([cells(n, "test") for n in names], 0)
    return score(y, structured(PO, k, rec, p_oof), rec)[2], score(yt, structured(PT, kt, rect, p_test), rect)[2]
a0, b0 = run(base)
print(f"shipped 9 groups: OOF {a0.mean():.2f} | test {b0.mean():.2f}")
rng = np.random.default_rng(0)
for c in cands:
    if c.startswith("only:"):
        names = c[5:].split("+")
    elif c.startswith("swap:"):              # swap:old>new,old2>new2
        names = list(base)
        for pair in c[5:].split(","):
            o, n = pair.split(">"); names[names.index(o)] = n
    else:
        names = base + c.split("+")
    a, b = run(names); d = a - a0
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f"{c:60s} OOF {a.mean():.2f} (Δ {d.mean():+.2f} [{np.percentile(boot, 2.5):+.2f},{np.percentile(boot, 97.5):+.2f}]) | test {b.mean():.2f}", flush=True)
