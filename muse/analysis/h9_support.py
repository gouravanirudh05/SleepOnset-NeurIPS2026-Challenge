from g_lib import *
SD11 = SD9 + ["fp_reve_dev_sd_mir", "lat_reve_dev_sd_mir"]
P, Pt = pool(SD11, "oof"), pool(SD11, "test")
N = np.bincount(ri); Nt = np.bincount(ri_t)
print("smallest N train+val:", np.sort(N)[:8], "test:", np.sort(Nt)[:5])
G, Gt = gate(P, k, p_oof[ri]), gate(Pt, kt, p_test[ri_t])
base = score(y, decode(G, k, CELL_VALUES), rec)[2]
for lo in (12, 15, 18, 24, 30):
    r = score(y, decode(G, k, CELL_VALUES, support=(lo, 360)), rec)[2]
    rt = score(yt, decode(Gt, kt, CELL_VALUES, support=(lo, 360)), rect)[2]
    d = r - base; a, b = boot_ci(d)
    print(f"support lo {lo}: OOF {r.mean():.3f} d {d.mean():+.3f} [{a:+.2f},{b:+.2f}] test {rt.mean():.3f}", flush=True)
