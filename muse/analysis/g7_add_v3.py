"""Pre-registered check: add candidate group(s) to sd11 under gate v3 (trimmed-length prior, a_off 0.5).
OOF Δ with paired bootstrap CI (500 recordings); test = 40 held-out recordings (fold models), secondary."""
import sys
exec(open("g3_prior.py").read().split("for nm, G in")[0])
SD11 = SD9 + ["fp_reve_dev_sd_mir", "lat_reve_dev_sd_mir"]
def ev(G):
    return run(pool(G, "oof"), "oof", 0, 0.5, "uni", True), run(pool(G, "test"), "test", 0, 0.5, "uni", True)
a0, b0 = ev(SD11)
print(f"sd11 gate v3: OOF {a0.mean():.2f} | test {b0.mean():.2f}", flush=True)
for c in sys.argv[1:]:
    a, b = ev(SD11 + c.split("+")); lo, hi = boot_ci(a - a0)
    print(f"+ {c:40s} OOF {a.mean():.2f} (Δ {a.mean()-a0.mean():+.2f} [{lo:+.2f},{hi:+.2f}]) | test {b.mean():.2f} (Δ {b.mean()-b0.mean():+.2f})", flush=True)
