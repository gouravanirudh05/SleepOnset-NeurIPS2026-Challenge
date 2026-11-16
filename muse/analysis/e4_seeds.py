"""Does doubling the seeds of every group help the gated ensemble?"""
import sys
sys.argv = sys.argv[:1]
exec(open("e1_structure.py").read().split("for arg in sys.argv[1:]:")[0])
G = "lat lat_d40 fine_phase fp_dev fp_postx fp_drop40 fp_l2".split()
def ens(names):
    return np.mean([cells(n, "oof") for n in names], 0), np.mean([cells(n, "test") for n in names], 0)
A = ens(G); B = ens([g + "_s23" for g in G]); AB = ens(G + [g + "_s23" for g in G])
res = {}
for tag, (PO, PT) in (("seeds 0-1 (as CV'd)", A), ("seeds 2-3", B), ("both: 4 seeds/group", AB)):
    a = score(y, structured(PO, k, rec, p_oof), rec)[2]; b = score(yt, structured(PT, kt, rect, p_test), rect)[2]
    res[tag] = a
    print(f"{tag:22s} gated OOF {a.mean():6.2f} | test {b.mean():6.2f}")
d = res["both: 4 seeds/group"] - (res["seeds 0-1 (as CV'd)"] + res["seeds 2-3"]) / 2
rng = np.random.default_rng(0); boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
print(f"doubling seeds vs average 2-seed ensemble: Δ {d.mean():+.2f} [{np.percentile(boot, 2.5):+.2f},{np.percentile(boot, 97.5):+.2f}]")
