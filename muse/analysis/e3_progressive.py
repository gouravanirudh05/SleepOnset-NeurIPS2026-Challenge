"""Progressive trim gate: P(on-grid) re-estimated at each of the first 6
windows (settling curve), then held. Compared with the window-0 gate."""
import sys
sys.argv = sys.argv[:1]
exec(open("e1_structure.py").read().split("for arg in sys.argv[1:]:")[0])
sys.path.insert(0, "/home/gourav-anirudh/Desktop/Sleep/data/muse_cv/analysis")
def multi(sig, o, n, nwin):
    f = [start_features(sig[:, o:o + 640], 128.0)]
    for j in range(1, nwin):
        w = sig[:, o + min(j, n - 1) * 640:o + (min(j, n - 1) + 1) * 640].astype(float)
        f.append(np.r_[np.sign(w.mean(1)) * np.log1p(np.abs(w.mean(1))), np.log(w.std(1) + 1e-3)])
    return np.concatenate(f)
D = {s: load(s) for s in ("train", "val", "test")}
P_oof = np.zeros((6, len(seqs))); P_te = np.zeros((6, len(tseqs)))
for nw in range(1, 7):
    X = {s: np.stack([multi(D[s]["sig"], o, n, nw) for o, n in zip(D[s]["rec_off"], D[s]["rec_n"])]) for s in D}
    Xtv = np.concatenate([X["train"], X["val"]])
    for tr, te in GroupKFold(5).split(Xtv, groups=subj):
        mu_, sd_ = Xtv[tr].mean(0), Xtv[tr].std(0) + 1e-6
        P_oof[nw - 1, te] = LogisticRegression(C=0.1, max_iter=5000).fit((Xtv[tr] - mu_) / sd_, grid[tr]).predict_proba((Xtv[te] - mu_) / sd_)[:, 1]
    mu_, sd_ = Xtv.mean(0), Xtv.std(0) + 1e-6
    P_te[nw - 1] = LogisticRegression(C=0.1, max_iter=5000).fit((Xtv - mu_) / sd_, grid).predict_proba((X["test"] - mu_) / sd_)[:, 1]
names = "lat+lat_d40+fine_phase+fp_dev+fp_postx+fp_drop40+fp_l2".split("+")
PO = np.mean([cells(n, "oof") for n in names], 0); PT = np.mean([cells(n, "test") for n in names], 0)
def prog(P, kk, rr, Pg):
    out = np.empty(len(kk))
    for j, q in enumerate(np.unique(rr)):
        m = rr == q; km = kk[m]
        Ntot = km[:, None] + 1 + np.round(CELL_VALUES[None, :] / 5)
        qg = Pg[np.minimum(km, 5), j][:, None]                      # gate refined over the first 6 windows
        Pm = qg * P[m] + (1 - qg) * restrict(P[m], (Ntot >= 180) & (Ntot <= 300))
        out[m] = decode(Pm, km, CELL_VALUES)
    return out
a0 = score(y, structured(PO, k, rec, p_oof), rec)[2]
a = score(y, prog(PO, k, rec, P_oof), rec)[2]; b = score(yt, prog(PT, kt, rect, P_te), rect)[2]
d = a - a0; rng = np.random.default_rng(0); boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
print(f"window-0 gate: OOF {a0.mean():.2f} | progressive gate: OOF {a.mean():.2f} (Δ {d.mean():+.2f} [{np.percentile(boot, 2.5):+.2f},{np.percentile(boot, 97.5):+.2f}]) test {b.mean():.2f}")
