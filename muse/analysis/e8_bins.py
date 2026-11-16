"""Per-bin error of the shipped 9-group ensemble (OOF): where the W-bMAE comes from."""
import sys
sys.argv = sys.argv[:1]
exec(open("e1_structure.py").read().split("for arg in sys.argv[1:]:")[0])
base = "fp_reve fp_reve_s23 fp_reve_dev fp_reve_d40 lat_reve lat_reve_d40 fp_postx fp_l2 lat".split()
PO = np.mean([cells(n, "oof") for n in base], 0)
pred = structured(PO, k, rec, p_oof)
yc = np.minimum(y, 600.0); b = bin_of(yc); e = np.abs(pred - yc)
per = score(y, pred, rec)[2]
# contribution of each bin to the per-recording score
contrib = np.zeros((len(np.unique(rec)), 4))
for j, q in enumerate(np.unique(rec)):
    m = rec == q; bm = b[m]; em = e[m]
    present = [i for i in range(4) if np.any(bm == i)]
    Z = SEV[present].sum()
    for i in present:
        contrib[j, i] = SEV[i] * em[bm == i].mean() / Z
print("score", per.mean(), "sum of contributions", contrib.sum(1).mean())
for i, nm in enumerate(["0-40", "40-90", "90-300", "300-600"]):
    print(f"bin {nm:8s} MAE {e[b == i].mean():6.1f}  contribution {contrib[:, i].mean():5.2f}  "
          f"mean pred {pred[b == i].mean():6.1f} mean true {yc[b == i].mean():6.1f}")
# error by windows-before-onset for the last 30 windows
kk_end = np.concatenate([np.arange((rec == q).sum())[::-1] for q in np.unique(rec)])
for w in [0, 2, 4, 7, 10, 14, 17, 24, 36, 60]:
    m = kk_end == w
    print(f"{w:3d} windows before end: true {yc[m].mean():6.1f} pred median {np.median(pred[m]):6.1f} MAE {e[m].mean():6.1f}")
