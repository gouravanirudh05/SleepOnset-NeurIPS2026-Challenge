"""Oracle personal latency prior on recording-level CV posteriors (participants shared across folds).

P_new(cell | k) ~ P(cell | k) * prior_p(N) / prior_g(N), N = k + 1 + cell (total windows),
prior_p = shrunk KDE (log N) of the participant's other recordings in the training folds.
    python e9_personal.py group+group ...
"""
import sys, os
args = sys.argv[1:]
sys.argv = sys.argv[:1]
os.environ["SLEEP_FOLDS"] = "record"
exec(open("e1_structure.py").read().split("for arg in sys.argv[1:]:")[0])
O = "/home/gourav-anirudh/Desktop/Sleep/data/muse_cv_rec"
from sklearn.model_selection import KFold
from mlib import load as _load
Nrec = np.array([len(s_[1]) for s_ in seqs]); subj_a = np.asarray(subj)
fold_of = np.zeros(len(seqs), int)
for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(np.zeros(len(seqs)))):
    fold_of[te] = f
Ngrid = np.arange(1, 400)
def kde(Ns, h):
    z = (np.log(Ngrid)[:, None] - np.log(np.asarray(Ns, float))[None, :]) / h
    p = np.exp(-0.5 * z ** 2).sum(1) / Ngrid           # density in N (log-normal kernel)
    return p / p.sum()
def personal_ratio(j, h, n0):
    tr = fold_of != fold_of[j]
    g = kde(Nrec[tr], h)
    own = Nrec[tr & (subj_a == subj_a[j])]
    if len(own) == 0:
        return np.ones_like(g)
    w = len(own) / (len(own) + n0)
    return (w * kde(own, h) + (1 - w) * g) / np.maximum(g, 1e-12)
def reweight(P, kk, rr, h, n0):
    out = P.copy()
    for j, q in enumerate(np.unique(rr)):
        m = rr == q
        ratio = personal_ratio(j, h, n0)
        Ntot = (kk[m][:, None] + 1 + np.arange(N_CELLS)[None, :]).clip(1, len(Ngrid))
        R = ratio[Ntot - 1]
        out[m] = P[m] * R
        out[m] /= out[m].sum(1, keepdims=True)
    return out
for arg in args:
    ns = arg.split("+")
    PO = np.mean([cells(n, "oof") for n in ns], 0)
    base = score(y, structured(PO, k, rec, p_oof), rec)[2]
    print(arg, f"recording-level OOF {base.mean():.2f}", flush=True)
    for h in (0.15, 0.3):
        for n0 in (0.5, 2, 5):
            a = score(y, structured(reweight(PO, k, rec, h, n0), k, rec, p_oof), rec)[2]
            d = a - base
            print(f"   h {h} n0 {n0}: {a.mean():.2f} (Δ {d.mean():+.2f}, on-grid {d[grid].mean():+.2f}, off {d[~grid].mean():+.2f})", flush=True)
