"""Gate probability recalibration on SD11: oracle, temperature on the logit, hard switch."""
from g_lib import *
SD11 = SD9 + ["fp_reve_dev_sd_mir", "lat_reve_dev_sd_mir"]
P, Pt = pool(SD11, "oof"), pool(SD11, "test")
def run(qr, qrt):
    r = score(y, decode(gate(P, k, qr[ri]), k, CELL_VALUES), rec)[2]
    rt = score(yt, decode(gate(Pt, kt, qrt[ri_t]), kt, CELL_VALUES), rect)[2]
    return r, rt
base, bt = run(p_oof, p_test)
print(f"v2 gate: {base.mean():.3f} test {bt.mean():.3f}")
o, ot = run(grid.astype(float), grid_te.astype(float)); print(f"oracle: {o.mean():.3f} test {ot.mean():.3f}")
op = (p_oof > 0) & (p_oof < 1)
print("open recs", op.sum(), "grid among open", grid[op].sum())
srt = np.argsort(p_oof[op]); print("open q (grid=1) sorted:", [(round(float(a),3), int(b)) for a, b in zip(p_oof[op][srt], grid[op][srt])][55:85])
lg = lambda p: np.log(np.clip(p, 1e-9, 1)) - np.log(np.clip(1 - p, 1e-9, 1))
sg = lambda z: 1 / (1 + np.exp(-z))
for T in (0.5, 0.25, 0.1, 2.0):
    for b in (0.0,):
        q = np.where(op, sg(lg(p_oof) / T + b), p_oof); qt = np.where((p_test > 0) & (p_test < 1), sg(lg(p_test) / T + b), p_test)
        r, rt = run(q, qt); d = r - base; lo, hi = boot_ci(d)
        print(f"T {T} b {b}: {r.mean():.3f} d {d.mean():+.3f} [{lo:+.2f},{hi:+.2f}] test {rt.mean():.3f}")
# per-recording loss of mis-gating: which grid recs lose most vs oracle
d = base - o
print("top recs gap vs oracle:", [(round(float(d[i]),2), int(grid[i]), round(float(p_oof[i]),3)) for i in np.argsort(-d)[:15]])
print("total gap", d.mean(), "from grid recs", d[grid].sum()/len(d), "from trim", d[~grid].sum()/len(d))
