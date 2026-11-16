"""Where does the remaining OOF error concentrate? (analysis only; QC flags are
whole-recording summaries and never model inputs)."""
import sys, glob
import pandas as pd
sys.argv = sys.argv[:1]
exec(open("e1_structure.py").read().split("for arg in sys.argv[1:]:")[0])
G = "lat lat_d40 fine_phase fp_dev fp_postx fp_drop40 fp_l2".split()
PO = np.mean([cells(n, "oof") for n in G], 0)
per = score(y, structured(PO, k, rec, p_oof), rec)[2]
srt = np.sort(per)[::-1]
print("per-recording OOF W-bMAE: median %.1f mean %.1f | top 10%% of recordings carry %.0f%% of total error" % (np.median(per), per.mean(), 100 * srt[:50].sum() / srt.sum()))
# signal-quality descriptors computed from the pre-N2 signal (analysis only)
qual = []
for s in ("train", "val"):
    d = load(s)
    for o, n in zip(d["rec_off"], d["rec_n"]):
        x = d["sig"][:, o:o + n * 640]
        qual.append([np.mean(np.abs(x) > 200), np.mean(np.abs(x) > 500), np.median(np.abs(x))])
qual = np.array(qual)
Nrec = np.array([len(s_[0]) for s_ in seqs])
from scipy.stats import spearmanr
for j, nm in enumerate(["frac |x|>200uV", "frac |x|>500uV", "median |x|"]):
    rho, p = spearmanr(qual[:, j], per)
    print(f"Spearman(error, {nm:15s}) = {rho:+.2f} (p={p:.3f})")
rho, p = spearmanr(Nrec, per); print(f"Spearman(error, pre-N2 length)      = {rho:+.2f} (p={p:.3f})")
q = qual[:, 0]; hi = q > np.percentile(q, 80)
print(f"recordings with most >200uV samples (top 20%): mean error {per[hi].mean():.1f} vs rest {per[~hi].mean():.1f}")
# error by on-grid and length bucket
for lo, hi_ in [(0, 60), (60, 120), (120, 180), (180, 301)]:
    m = (Nrec >= lo) & (Nrec < hi_)
    print(f"pre-N2 {lo*5/60:4.1f}-{hi_*5/60:4.1f} min: n={m.sum():3d} on-grid {np.mean(grid[m]):.2f} mean error {per[m].mean():.1f}")
