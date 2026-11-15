"""Train the final spectral-LogReg + CNN ensemble and export its artifacts.

1. Sanity check: LogReg (pooled spectral features) fitted on train, combined
   2:1 with the saved train-only CNN probabilities, scored on val/test.
2. Final fit on train+val (62 subjects): LogReg + CNN (fixed epoch budget
   chosen on val), scored on the held-out test split.
3. Writes ``<out>/model.npz`` (numpy arrays) and ``<out>/cnn.pt``; ship them
   with ``spec_cnn_submission_template.py`` as ``submission.py``.

    python train_final.py --out ../submissions/spec_cnn
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

import sleepkit as sk
from run_cnn import SleepNet, augment, normalize, resample

A = Path.home() / "Desktop/NeurIPS/data/arrays"
LOGREG_C, CNN_EPOCHS, W_LOGREG = 0.1, 20, 2 / 3


def standardize(train, *others):
    mu, sd = train.mean(0), train.std(0) + 1e-6
    return mu, sd, [(x - mu) / sd for x in (train, *others)]


def fit_logreg(Z, c):
    return LogisticRegression(C=LOGREG_C, max_iter=3000).fit(Z, c)


def train_cnn(x, s, c, n_classes, epochs, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    model = SleepNet(n_classes, s.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    steps = epochs * int(np.ceil(len(c) / 128))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(len(c)).split(128):
            sb = s[idx] + 0.05 * torch.randn(len(idx), s.shape[1])
            loss = F.cross_entropy(model(augment(x[idx]), sb), c[idx],
                                   label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        print(f"  cnn epoch {ep + 1}/{epochs}", flush=True)
    return model.eval()


@torch.no_grad()
def cnn_proba(model, x, s):
    return torch.cat([F.softmax(model(x[i:i + 512], s[i:i + 512]), -1)
                      for i in range(0, len(x), 512)]).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sfreq = json.loads((A / "meta.json").read_text())["sfreq"]
    D = {s: np.load(A / f"{s}.npz") for s in ("train", "val", "test")}
    y = {s: D[s]["y"] for s in D}
    spec = {s: sk.flatten_channels(np.load(A / f"spec_{s}.npy"), "pool") for s in D}
    vals = sk.class_values(y["train"])
    wb, ws = sk.metric_weights(y["train"]), sk.metric_weights(y["train"], sk.SEVERITY)

    def score(tag, p_te):
        print(f"{tag}: test bMAE {sk.bmae(y['test'], sk.decode(p_te, vals, wb)):.1f} "
              f"W-bMAE {sk.bmae(y['test'], sk.decode(p_te, vals, ws), sk.SEVERITY):.1f} "
              f"per-bin {sk.per_bin(y['test'], sk.decode(p_te, vals, wb))}", flush=True)

    # 1. Train-only check of the pooled-feature ensemble.
    _, _, (ztr, zva, zte) = standardize(spec["train"], spec["val"], spec["test"])
    lr = fit_logreg(ztr, sk.to_class(y["train"]))
    cnn_va = np.load(A / "proba_cnn_spec_w64_s0_val.npy")
    cnn_te = np.load(A / "proba_cnn_spec_w64_s0_test.npy")
    p_va = W_LOGREG * lr.predict_proba(zva) + (1 - W_LOGREG) * cnn_va
    print(f"[train-only] val bMAE {sk.bmae(y['val'], sk.decode(p_va, vals, wb)):.1f}")
    score("[train-only] logreg", lr.predict_proba(zte))
    score("[train-only] ensemble", W_LOGREG * lr.predict_proba(zte) + (1 - W_LOGREG) * cnn_te)

    # 2. Final fit on train+val.
    s_all = np.concatenate([spec["train"], spec["val"]])
    y_all = np.concatenate([y["train"], y["val"]])
    c_all = sk.to_class(y_all)
    mu, sd, (z_all, z_te) = standardize(s_all, spec["test"])
    lr = fit_logreg(z_all, c_all)

    x_all = normalize(resample(torch.from_numpy(
        np.concatenate([D["train"]["X"], D["val"]["X"]])), sfreq))
    x_te = normalize(resample(torch.from_numpy(D["test"]["X"]), sfreq))
    zt_all = torch.tensor(z_all, dtype=torch.float32)
    zt_te = torch.tensor(z_te, dtype=torch.float32)
    cnn = train_cnn(x_all, zt_all, torch.from_numpy(c_all), len(vals), CNN_EPOCHS)

    p_lr, p_cnn = lr.predict_proba(z_te), cnn_proba(cnn, x_te, zt_te)
    score("[train+val] logreg", p_lr)
    score("[train+val] cnn", p_cnn)
    score("[train+val] ensemble", W_LOGREG * p_lr + (1 - W_LOGREG) * p_cnn)

    # 3. Export: everything as plain arrays + a torch state dict.
    np.savez(args.out / "model.npz",
             spec_mean=mu, spec_std=sd,
             lr_coef=lr.coef_, lr_intercept=lr.intercept_,
             class_values=vals.astype(np.float64),
             w_bmae=wb, w_severity=ws, w_logreg=np.float64(W_LOGREG))
    torch.save(cnn.state_dict(), args.out / "cnn.pt")
    print("saved", sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
