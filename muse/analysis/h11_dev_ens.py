"""Pre-specified dev-family ensembles vs SD11 (gate v2), paired bootstrap CI."""
from g_lib import *
SD11 = SD9 + ["fp_reve_dev_sd_mir", "lat_reve_dev_sd_mir"]
DEVF = ["fp_reve_dev_sd50_pd30", "fp_reve_dev_sd_mir", "fp_reve_dev_sd_mir_s23", "fp_reve_dev_d40_sd_mir",
        "lat_reve_dev_sd_mir", "lat_reve_dev_sd_mir_s23", "lat_reve_dev_d40_sd_mir"]
E = {
    "SD11 + 4 new": SD11 + ["fp_reve_dev_sd_mir_s23", "lat_reve_dev_sd_mir_s23", "fp_reve_dev_d40_sd_mir", "lat_reve_dev_d40_sd_mir"],
    "dev7": DEVF,
    "dev7 + postx + lat": DEVF + ["fp_postx", "lat"],
    # SD9 with each REVE member replaced by its dev counterpart
    "SD9-dev": ["fp_reve_dev_sd_mir", "fp_reve_dev_sd_mir_s23", "fp_reve_dev_sd50_pd30", "fp_reve_dev_d40_sd_mir",
                "lat_reve_dev_sd_mir", "lat_reve_dev_d40_sd_mir", "fp_postx", "fp_l2", "lat"],
}
base, bt = per_rec(pool(SD11, "oof")), per_rec(pool(SD11, "test"), "test")
print(f"SD11: OOF {base.mean():.3f} test {bt.mean():.3f}")
for n in DEVF[2:3] + DEVF[3:4] + DEVF[5:]:
    print(f"  {n} alone gated: {per_rec(cells(n, 'oof')).mean():.3f}")
for nm, S in E.items():
    r, rt = per_rec(pool(S, "oof")), per_rec(pool(S, "test"), "test")
    d = r - base; lo, hi = boot_ci(d)
    print(f"{nm:22s}: OOF {r.mean():.3f} d {d.mean():+.3f} [{lo:+.2f},{hi:+.2f}] test {rt.mean():.3f}", flush=True)
