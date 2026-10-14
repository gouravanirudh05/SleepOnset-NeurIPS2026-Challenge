"""Train channel-agnostic CNN classifiers over latency classes.

The encoder is shared across channels (any C), the input is resampled to
100 Hz (any sfreq), and the head outputs a distribution over latency classes
that ``sleepkit.decode`` turns into a metric-optimal point prediction.
Selection is on val bMAE; test is reported for the chosen epoch.

    python run_cnn.py --arch cnn|cnn_spec --epochs 30
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import sleepkit as sk

TARGET_SFREQ = 100.0


class ChannelEncoder(nn.Module):
    """1-D CNN on one channel (B*C, 1, T) -> (B*C, D)."""

    def __init__(self, width=64, dropout=0.3):
        super().__init__()
        w = width

        def block(cin, cout, k, pool):
            return nn.Sequential(
                nn.Conv1d(cin, cout, k, padding=k // 2, bias=False),
                nn.BatchNorm1d(cout), nn.GELU(), nn.MaxPool1d(pool))

        self.net = nn.Sequential(
            nn.Conv1d(1, w, 25, stride=3, padding=12, bias=False),  # ~0.25 s
            nn.BatchNorm1d(w), nn.GELU(), nn.MaxPool1d(2),
            block(w, w, 9, 2), block(w, 2 * w, 9, 2),
            block(2 * w, 2 * w, 7, 2), nn.Dropout(dropout),
        )
        self.out_dim = 4 * w

    def forward(self, x):
        h = self.net(x)
        return torch.cat([h.mean(-1), h.amax(-1)], dim=-1)


class SleepNet(nn.Module):
    def __init__(self, n_classes, n_spec=0, width=64, dropout=0.3):
        super().__init__()
        self.enc = ChannelEncoder(width, dropout)
        d = self.enc.out_dim
        self.n_spec = n_spec
        if n_spec:
            self.spec = nn.Sequential(nn.Linear(n_spec, 128), nn.GELU(),
                                      nn.Dropout(dropout))
            d += 128
        self.head = nn.Sequential(nn.Linear(d, 256),
                                  nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(256, n_classes))

    def forward(self, x, spec=None):
        B, C, T = x.shape
        h = self.enc(x.reshape(B * C, 1, T)).reshape(B, C, -1).mean(1)
        if self.n_spec:
            h = torch.cat([h, self.spec(spec)], -1)
        return self.head(h)


def resample(x, sfreq):
    n = int(round(x.shape[-1] * TARGET_SFREQ / sfreq))
    return F.interpolate(x, size=n, mode="linear", align_corners=False)


def normalize(x):
    # Per-window, per-channel robust scale (median abs) keeps relative power
    # information across bands while removing session gain.
    scale = x.abs().median(-1, keepdim=True).values.clamp_min(1e-3)
    return (x / scale).clamp(-50, 50)


def augment(x):
    B, C, T = x.shape
    x = x * torch.exp(0.2 * torch.randn(B, C, 1))            # gain jitter
    shift = np.random.randint(0, T)
    x = torch.roll(x, shift, dims=-1)                         # circular shift
    x = x + 0.05 * torch.randn_like(x)
    if C > 1 and np.random.rand() < 0.3:                      # channel drop
        keep = torch.rand(B, C, 1) > 0.3
        keep[:, 0] |= ~keep.any(1)
        x = x * keep
    if np.random.rand() < 0.5:
        x = -x                                                # polarity
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cnn", choices=["cnn", "cnn_spec"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arrays", default=str(Path.home() / "Desktop/NeurIPS/data/arrays"))
    ap.add_argument("--save", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    A = Path(args.arrays)
    sfreq = json.loads((A / "meta.json").read_text())["sfreq"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def load(s):
        d = np.load(A / f"{s}.npz")
        x = normalize(resample(torch.from_numpy(d["X"]), sfreq))
        spec = None
        if args.arch == "cnn_spec":
            spec = torch.from_numpy(sk.flatten_channels(np.load(A / f"spec_{s}.npy"), "pool"))
        return x, spec, d["y"]

    (xtr, str_, ytr), (xva, sva, yva), (xte, ste, yte) = load("train"), load("val"), load("test")
    if str_ is not None:
        mu, sd = str_.mean(0), str_.std(0) + 1e-6
        str_, sva, ste = [(s - mu) / sd for s in (str_, sva, ste)]
    vals = sk.class_values(ytr)
    ctr = torch.from_numpy(sk.to_class(ytr))
    wb, ws = sk.metric_weights(ytr), sk.metric_weights(ytr, sk.SEVERITY)

    model = SleepNet(len(vals), 0 if str_ is None else str_.shape[1], args.width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * int(np.ceil(len(ytr) / 128))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    print(f"{args.arch} params={sum(p.numel() for p in model.parameters())/1e3:.0f}k dev={dev}")

    @torch.no_grad()
    def proba(x, s):
        model.eval()
        out = []
        for i in range(0, len(x), 512):
            sb = None if s is None else s[i:i + 512].to(dev)
            out.append(F.softmax(model(x[i:i + 512].to(dev), sb), -1).cpu())
        return torch.cat(out).numpy()

    best = (1e9, None)
    for ep in range(args.epochs):
        model.train(); t = time.time(); perm = torch.randperm(len(ytr)); tot = 0
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            xb = augment(xtr[idx]).to(dev)
            sb = None if str_ is None else (str_[idx] + 0.05 * torch.randn(len(idx), str_.shape[1])).to(dev)
            loss = F.cross_entropy(model(xb, sb), ctr[idx].to(dev), label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(idx)
        pv = proba(xva, sva)
        v = sk.bmae(yva, sk.decode(pv, vals, wb))
        msg = f"ep {ep:2d} loss {tot/len(ytr):.3f} val bMAE {v:6.1f} ({time.time()-t:.0f}s)"
        if v < best[0]:
            best = (v, {k: t_.detach().clone() for k, t_ in model.state_dict().items()}, ep)
            msg += " *"
        print(msg, flush=True)

    model.load_state_dict(best[1])
    pv, pt = proba(xva, sva), proba(xte, ste)
    tag = f"{args.arch}_w{args.width}_s{args.seed}"
    np.save(A / f"proba_{tag}_val.npy", pv); np.save(A / f"proba_{tag}_test.npy", pt)
    p = sk.decode(pt, vals, wb)
    print(f"BEST ep {best[2]} val bMAE {best[0]:.1f} | test bMAE {sk.bmae(yte, p):.1f} "
          f"W-bMAE {sk.bmae(yte, sk.decode(pt, vals, ws), sk.SEVERITY):.1f} per-bin {sk.per_bin(yte, p)}")
    if args.save:
        torch.save(best[1], args.save)


if __name__ == "__main__":
    main()
