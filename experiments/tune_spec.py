"""Spectral feature variants + linear/MLP heads (fast)."""
import json, numpy as np, torch, torch.nn.functional as F, sleepkit as sk
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
A = "/home/gourav-anirudh/Desktop/NeurIPS/data/arrays/"
sf = json.load(open(A + "meta.json"))["sfreq"]
D = {s: np.load(A + f"{s}.npz") for s in ("train", "val", "test")}
y = {s: D[s]["y"] for s in D}
vals = sk.class_values(y["train"]); ctr = sk.to_class(y["train"])
wb, ws = sk.metric_weights(y["train"]), sk.metric_weights(y["train"], sk.SEVERITY)

def logpsd(X):
    f, p = sk._welch(X.astype(np.float64), sf)
    k = (f >= 0.5) & (f <= 35)
    return np.log(p[..., k] + 1e-12).astype(np.float32)       # (N,C,~70)

spec = {s: np.load(A + f"spec_{s}.npy") for s in D}
psd = {s: logpsd(D[s]["X"]) for s in D}
sets = {
    "spec concat": {s: sk.flatten_channels(spec[s]) for s in D},
    "spec pooled": {s: sk.flatten_channels(spec[s], "pool") for s in D},
    "spec+psd concat": {s: np.concatenate([sk.flatten_channels(spec[s]), psd[s].reshape(len(psd[s]), -1)], 1) for s in D},
    "spec+psd pooled": {s: np.concatenate([sk.flatten_channels(spec[s], "pool"), psd[s].mean(1)], 1) for s in D},
}
def ev(pv, pt):
    return (sk.bmae(y["val"], sk.decode(pv, vals, wb)), sk.bmae(y["test"], sk.decode(pt, vals, wb)),
            sk.bmae(y["test"], sk.decode(pt, vals, ws), sk.SEVERITY))
best = {}
for name, X in sets.items():
    sc = StandardScaler().fit(X["train"]); Z = {s: sc.transform(X[s]) for s in X}
    for C in (0.003, 0.01, 0.03, 0.1):
        m = LogisticRegression(C=C, max_iter=3000).fit(Z["train"], ctr)
        r = ev(m.predict_proba(Z["val"]), m.predict_proba(Z["test"]))
        print(f"LogReg {name:16s} C={C:<6} val {r[0]:6.1f} test {r[1]:6.1f} W {r[2]:5.1f}", flush=True)
    # small MLP, 3 seeds averaged
    torch.manual_seed(0)
    Pv, Pt = 0, 0
    for seed in range(3):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(Z["train"].shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.5),
                                  torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Dropout(0.5), torch.nn.Linear(256, len(vals)))
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
        xt, yt = torch.tensor(Z["train"], dtype=torch.float32), torch.tensor(ctr)
        bestv = (1e9, None)
        for ep in range(40):
            net.train()
            for idx in torch.randperm(len(yt)).split(256):
                xb = xt[idx] + 0.1 * torch.randn(len(idx), xt.shape[1])
                loss = F.cross_entropy(net(xb), yt[idx], label_smoothing=0.05)
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                pv = F.softmax(net(torch.tensor(Z["val"], dtype=torch.float32)), -1).numpy()
            v = sk.bmae(y["val"], sk.decode(pv, vals, wb))
            if v < bestv[0]:
                with torch.no_grad():
                    pt = F.softmax(net(torch.tensor(Z["test"], dtype=torch.float32)), -1).numpy()
                bestv = (v, pv, pt)
        Pv, Pt = Pv + bestv[1] / 3, Pt + bestv[2] / 3
    r = ev(Pv, Pt)
    print(f"MLPx3  {name:16s}          val {r[0]:6.1f} test {r[1]:6.1f} W {r[2]:5.1f}", flush=True)
    tag = name.replace(" ", "_").replace("+", "")
    np.save(A + f"proba_mlp_{tag}_val.npy", Pv); np.save(A + f"proba_mlp_{tag}_test.npy", Pt)
