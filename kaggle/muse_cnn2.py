"""Muse streamed sleep onset, round 2: learned raw-signal encoders + causal GRU (Kaggle GPU).

Round-2 changes: fp32 training (fp16 hurt the GRU), 30-s epoch-phase inputs
and 5-s classes (most first-N2 annotations sit on a 30-s grid from the
recording start), and a 30-s-context CNN (the current + 5 previous windows).


Each 5-s window (4 Muse channels, raw microvolts, log-compressed) goes through
a small CNN; its embedding is concatenated with the handcrafted window
features (``muse/features.py``) and fed to the causal GRU used locally
(elapsed time as input, posterior over uncapped remaining time, per-recording
W-bMAE Bayes decoding). Everything trains end-to-end on whole recordings.

Participant-grouped 5-fold CV on train+val (same folds and recording order as
``muse/cv_gru.py``) for three arms: "feat" (control = local GRU), "cnnfeat",
"cnn". Saves out-of-fold and test posteriors (test = mean of fold models).
SLEEP_MODE=final trains on all train+val and saves the weights instead.
"""

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from torch import nn

SMOKE = os.environ.get("SLEEP_SMOKE") == "1"
MODE = os.environ.get("SLEEP_MODE", "cv")
ARMS = json.loads(os.environ.get("SLEEP_ARMS", "null") or "null") or [
    {"name": "feat", "cnn": False, "feat": True},
    {"name": "cnnfeat", "cnn": True, "feat": True},
    {"name": "cnn30feat", "cnn": True, "feat": True, "ctx": 6},
]
SEEDS = [0, 1]
EPOCHS = 2 if SMOKE else 15
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(os.environ.get("SLEEP_OUT", "./out"))
OUT.mkdir(parents=True, exist_ok=True)

WIN, WIN_S = 640, 5.0
SEV = np.array([10.0, 5.0, 3.0, 1.0])
BIN_EDGES = np.array([0.0, 40.0, 90.0, 300.0, 600.0])
EDGES = np.r_[np.arange(0, 121, 5), [140, 160, 180, 200, 225, 250, 275, 300, 350, 400,
                                     450, 500, 550, 600, 700, 800, 900, 1050, 1200, 1400,
                                     1801]].astype(float)
K = len(EDGES) - 1


def find_data():
    for root in [Path("/kaggle/input"), Path(os.environ.get("SLEEP_DATA", "."))]:
        hits = sorted(root.rglob("feat_train.npy")) if root.exists() else []
        if hits:
            return hits[0].parent
    raise FileNotFoundError("feat_train.npy not found")


DATA = find_data()


def bin_of(y):
    return np.clip(np.digitize(y, BIN_EDGES[1:-1]), 0, 3)


def wbmae_rec(y, p):
    b, e = bin_of(y), np.abs(p - y)
    nb = [i for i in range(4) if np.any(b == i)]
    return float(sum(SEV[i] * e[b == i].mean() for i in nb) / SEV[nb].sum())


def score(y, pred, rec):
    return float(np.mean([wbmae_rec(y[rec == r], pred[rec == r]) for r in np.unique(rec)]))


def class_of(r):
    return np.clip(np.digitize(r, EDGES[1:-1]), 0, K - 1)


def decode(proba, k, values, support=(12, 360)):
    vc = np.minimum(values, 600.0)
    b = bin_of(vc)
    Ntot = k[:, None] + 1 + np.round(values[None, :] / WIN_S)
    cnt = np.stack([np.minimum(Ntot, 8), np.clip(Ntot - 8, 0, 10),
                    np.clip(Ntot - 18, 0, 42), np.maximum(Ntot - 60, 0)], -1)
    Z = (SEV[None, None, :] * (cnt > 0)).sum(-1)
    nb = np.take_along_axis(cnt, b[None, :, None].repeat(len(k), 0), -1)[..., 0]
    ok = (Ntot >= support[0]) & (Ntot <= support[1])
    proba = np.where((proba * ok).sum(1, keepdims=True) > 0, proba * ok, proba)
    w = proba * SEV[b][None, :] / np.maximum(nb, 1) / Z
    order = np.argsort(vc, kind="stable")
    cw = np.cumsum(w[:, order], 1)
    return vc[order][np.argmax(cw >= cw[:, -1:] / 2, 1)]


def channel_masks(d=210, n_per=35):
    sig_ch = [{0}, {1}, {2}, {3}, {1, 2}, {0, 3}]
    cols = [sig_ch[s] for s in range(6) for _ in range(n_per)]
    assert len(cols) == d
    return np.array([[c in s for s in cols] for c in range(4)])


# ------------------------------------------------------------------ data
def load_split(s):
    d = np.load(DATA / f"{s}.npz")
    feat = np.load(DATA / f"feat_{s}.npy")
    recs = []
    y = d["y"].astype(np.float64)
    for i, (o, n) in enumerate(zip(d["rec_off"], d["rec_n"])):
        if SMOKE and i >= 12:
            break
        n = int(n)
        sig = d["sig"][:, o:o + n * WIN].reshape(4, n, WIN).transpose(1, 0, 2)
        a = int(np.sum(d["rec_n"][:i]))
        yy = y[a:a + n]
        r = yy[-1] + WIN_S * (n - 1 - np.arange(n))
        recs.append({"sig": np.ascontiguousarray(sig), "feat": feat[a:a + n], "y": yy, "r": r,
                     "k": np.arange(n), "subject": int(d["rec_subject"][i])})
    return recs


TRVA = load_split("train") + load_split("val")
TEST = load_split("test")
Fall = np.concatenate([r["feat"] for r in TRVA])
MU, SD = Fall.mean(0), Fall.std(0) + 1e-6
VALUES = (lambda r: np.array([np.median(r[class_of(r) == j]) if np.any(class_of(r) == j)
                              else (EDGES[j] + EDGES[j + 1]) / 2 for j in range(K)]))(
    np.concatenate([r["r"] for r in TRVA]))
MASK = torch.as_tensor(channel_masks(), device=DEV)
for rec in TRVA + TEST:
    rec["sig_t"] = torch.as_tensor(rec["sig"], dtype=torch.float16, device=DEV)
    rec["feat_t"] = torch.as_tensor((rec["feat"] - MU) / SD, dtype=torch.float32, device=DEV)
    rec["k_t"] = torch.as_tensor(rec["k"], device=DEV)
    rec["c_t"] = torch.as_tensor(class_of(rec["r"]), device=DEV)


# ----------------------------------------------------------------- model
class WinCNN(nn.Module):
    """Raw window (4, 640) uV -> embedding; signed log compression keeps amplitude."""

    def __init__(self, out=64, ctx=1):
        super().__init__()
        def blk(i, o, k):
            return [nn.Conv1d(i, o, k, stride=2, padding=k // 2), nn.BatchNorm1d(o), nn.GELU()]
        layers = blk(4, 32, 25) + blk(32, 64, 9) + blk(64, 96, 9) + blk(96, 128, 9) + blk(128, 128, 9)
        if ctx > 1:                                   # 30 s: two more downsampling stages
            layers += blk(128, 128, 9) + blk(128, 128, 9)
        self.net = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.Linear(256, out), nn.LayerNorm(out))

    def forward(self, x):
        x = torch.sign(x) * torch.log1p(x.abs() / 10.0)
        h = self.net(x)
        return self.fc(torch.cat([h.mean(-1), h.std(-1)], -1))


class SeqModel(nn.Module):
    def __init__(self, use_cnn, use_feat, d_feat=210, hidden=128, emb=96, cnn_out=64, drop=0.25,
                 ctx=1):
        super().__init__()
        self.use_cnn, self.use_feat = use_cnn, use_feat
        self.cnn = WinCNN(cnn_out, ctx) if use_cnn else None
        d_in = (d_feat if use_feat else 0) + (cnn_out if use_cnn else 0)
        self.inp = nn.Sequential(nn.Dropout(drop), nn.Linear(d_in, emb), nn.GELU(), nn.LayerNorm(emb))
        self.gru = nn.GRU(emb + 8, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden + emb + 8, K))

    @staticmethod
    def time_feats(k):
        kf = k.float()
        return torch.cat([torch.stack([kf / 100.0, torch.log1p(kf) / 5.0], -1),
                          F.one_hot((k + 1) % 6, 6).float()], -1)

    def forward(self, feat, raw, k, lens, h=None):
        """feat (B, L, D), raw (sum(lens), 4, T) valid windows in order, k (B, L)."""
        parts = []
        if self.use_feat:
            parts.append(feat)
        if self.use_cnn:
            e = self.cnn(raw)                                     # (M, cnn_out)
            E = torch.zeros(feat.shape[0], feat.shape[1], e.shape[-1], device=e.device, dtype=e.dtype)
            off = 0
            for b, n in enumerate(lens):
                E[b, :n] = e[off:off + n]
                off += n
            parts.append(E.float())
        x = torch.cat(parts, -1)
        z = torch.cat([self.inp(x), self.time_feats(k)], -1)
        o, h = self.gru(z, h)
        return self.head(torch.cat([o, z], -1)), h


def context(s, ctx):
    """(n, 4, T) windows -> (n, 4, ctx*T): each window with its ctx-1 predecessors."""
    if ctx == 1:
        return s
    n = s.shape[0]
    pad = torch.cat([torch.zeros(ctx - 1, *s.shape[1:], device=s.device, dtype=s.dtype), s])
    idx = torch.arange(n, device=s.device)[:, None] + torch.arange(ctx, device=s.device)[None]
    return pad[idx].permute(0, 2, 1, 3).reshape(n, s.shape[1], -1)


CTX = 1


def make_batch(recs, gen, train):
    L = max(len(r["k"]) for r in recs)
    B = len(recs)
    feat = torch.zeros(B, L, 210, device=DEV)
    k = torch.zeros(B, L, dtype=torch.long, device=DEV)
    c = torch.full((B, L), -100, dtype=torch.long, device=DEV)
    raws, lens = [], []
    for b, r in enumerate(recs):
        n = len(r["k"])
        f, s = r["feat_t"], r["sig_t"].float()
        if train:
            f = f + 0.1 * torch.randn(f.shape, device=DEV, generator=gen)
            if torch.rand(1, device=DEV, generator=gen).item() < 0.5:       # polarity flip
                s = -s
            if torch.rand(1, device=DEV, generator=gen).item() < 0.15:      # lose one channel
                ch = int(torch.randint(0, 4, (1,), device=DEV, generator=gen).item())
                f = f.clone(); f[:, MASK[ch]] = 0.0
                s = s.clone(); s[:, ch] = 0.0
        feat[b, :n], k[b, :n], c[b, :n] = f, r["k_t"], r["c_t"]
        raws.append(context(s, CTX)); lens.append(n)
    return feat, torch.cat(raws), k, c, lens


@torch.no_grad()
def posterior(model, recs):
    model.eval()
    out = []
    for r in recs:
        feat, raw, k, _, lens = make_batch([r], None, False)
        logits, _ = model(feat, raw, k, lens)
        out.append(F.softmax(logits[0].float(), -1).cpu().numpy())
    return np.concatenate(out)


def train_one(arm, recs, seed):
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    model = SeqModel(arm["cnn"], arm["feat"], ctx=arm.get("ctx", 1)).to(DEV)
    bs = 16
    steps = EPOCHS * math.ceil(len(recs) / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=False)
    rng = np.random.default_rng(seed)
    for ep in range(EPOCHS):
        model.train()
        perm = rng.permutation(len(recs))
        for i in range(0, len(perm), bs):
            feat, raw, k, c, lens = make_batch([recs[j] for j in perm[i:i + bs]], gen, True)
            logits, _ = model(feat, raw, k, lens)
            loss = F.cross_entropy(logits.float().reshape(-1, K), c.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
    return model


def main():
    print("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "",
          "| train+val recordings", len(TRVA), "| test", len(TEST), flush=True)
    yo = np.concatenate([r["y"] for r in TRVA]); ko = np.concatenate([r["k"] for r in TRVA])
    ro = np.concatenate([np.full(len(r["k"]), i) for i, r in enumerate(TRVA)])
    yt = np.concatenate([r["y"] for r in TEST]); kt = np.concatenate([r["k"] for r in TEST])
    rt = np.concatenate([np.full(len(r["k"]), i) for i, r in enumerate(TEST)])
    np.save(OUT / "class_values.npy", VALUES)
    np.savez(OUT / "norm.npz", mu=MU, sd=SD, values=VALUES)
    subj = np.array([r["subject"] for r in TRVA])
    offs = np.r_[0, np.cumsum([len(r["k"]) for r in TRVA])]
    global CTX
    for arm in ARMS:
        t0 = time.time()
        CTX = arm.get("ctx", 1)
        if MODE == "final":
            for seed in arm.get("seeds", [0, 1, 2, 3]):
                m = train_one(arm, TRVA, seed)
                torch.save({k_: v.detach().cpu() for k_, v in m.state_dict().items()},
                           OUT / f"final_{arm['name']}_s{seed}.pt")
                pt = posterior(m, TEST)
                print(f"final {arm['name']} s{seed}: test W-bMAE {score(yt, decode(pt, kt, VALUES), rt):.2f}", flush=True)
            continue
        oof, pt = np.zeros((len(yo), K)), np.zeros((len(yt), K))
        n_splits = 2 if SMOKE else 5
        for f, (tr, te) in enumerate(GroupKFold(n_splits).split(np.zeros(len(TRVA)), groups=subj)):
            for seed in SEEDS:
                m = train_one(arm, [TRVA[i] for i in tr], 100 * f + seed)
                p = posterior(m, [TRVA[i] for i in te])
                idx = np.concatenate([np.arange(offs[i], offs[i + 1]) for i in te])
                oof[idx] += p / len(SEEDS)
                pt += posterior(m, TEST) / (n_splits * len(SEEDS))
        w_oof, w_te = score(yo, decode(oof, ko, VALUES), ro), score(yt, decode(pt, kt, VALUES), rt)
        np.save(OUT / f"oof_{arm['name']}.npy", oof.astype(np.float32))
        np.save(OUT / f"test_{arm['name']}.npy", pt.astype(np.float32))
        with open(OUT / "results.jsonl", "a") as fh:
            fh.write(json.dumps({"arm": arm, "oof_wbmae": w_oof, "test_wbmae": w_te,
                                 "sec": time.time() - t0}) + "\n")
        print(f"== {arm['name']}: OOF W-bMAE {w_oof:.2f} | test {w_te:.2f} | {time.time()-t0:.0f}s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
