"""Muse sleep onset: REVE-base (LoRA) per-window posteriors with a recording-baseline
contrast, for stacking (Kaggle GPU).

Same encoder and recipe as ``muse_reve_stack.py`` (5-s window, 128 Hz -> 200 Hz,
z-scored per channel, plus the channels' log amplitude; LoRA on the attention
projections; 21 classes of uncapped remaining time). The head also sees the
causal running mean of the recording's embeddings and log amplitudes up to the
current window, and the difference from it, so it can judge a window against
the participant's own earlier EEG (the raw-signal analogue of the GRU's ``dev``
inputs). During training the baseline embeddings come from a no-grad pass at
the start of every epoch; held-out and test outputs use the final model
throughout, like streaming (each window's embedding is computed once and kept).

- 5 participant-grouped folds over train+val (same folds and recording
  order as ``muse/cv_gru.py``): out-of-fold log-probabilities for every
  train/val window, and the fold average for test;
- one model on all train+val: test log-probabilities and weights for the
  submission.
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

try:
    import braindecode  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "braindecode==1.8.1"], check=True)

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold, KFold
from torch import nn
import braindecode.augmentation as A
import braindecode.models as M

SMOKE = os.environ.get("SLEEP_SMOKE") == "1"
EPOCHS = 1 if SMOKE else int(os.environ.get("SLEEP_EPOCHS", "5"))
SEED_OFF = 0            # seed offset: 0 reproduces the first run
PREFIX = "revedev"      # output file prefix
FOLDS = "participant"   # "participant": GroupKFold by participant; "record": KFold over recordings
                        # (participants shared across folds, like the warm-up test); must match cv_gru
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(os.environ.get("SLEEP_OUT", "./out"))
OUT.mkdir(parents=True, exist_ok=True)
CH = ["TP9", "AF7", "AF8", "TP10"]
FS_IN, WIN, SFREQ, N_REVE = 128.0, 640, 200, 1000
EDGES = np.array([0, 10, 20, 30, 40, 55, 70, 90, 120, 160, 200, 250, 300, 375, 450, 525,
                  600, 750, 900, 1100, 1350, 1801.0])
K = len(EDGES) - 1


def find_data():
    for root in [Path("/kaggle/input"), Path(os.environ.get("SLEEP_DATA", "."))]:
        hits = sorted(root.rglob("feat_train.npy")) if root.exists() else []
        if hits:
            return hits[0].parent
    raise FileNotFoundError("data not found")


DATA = find_data()


def load_split(s):
    d = np.load(DATA / f"{s}.npz")
    sig = d["sig"]                      # read once (npz members re-read on every access)
    X, R, subj, rid, kk = [], [], [], [], []
    y = d["y"].astype(np.float64)
    a = 0
    for i, (o, n) in enumerate(zip(d["rec_off"], d["rec_n"])):
        n = int(n)
        if SMOKE and i >= 10:
            break
        X.append(np.ascontiguousarray(sig[:, o:o + n * WIN].reshape(4, n, WIN).transpose(1, 0, 2)))
        R.append(y[a + n - 1] + 5.0 * (n - 1 - np.arange(n)))
        subj.append(int(d["rec_subject"][i])); rid.append(np.full(n, i)); kk.append(np.arange(n))
        a += n
    return np.concatenate(X), np.concatenate(R), np.array(subj), np.concatenate(rid), np.concatenate(kk)


Xtr, Rtr, Str, RIDtr, Ktr = load_split("train")
Xva, Rva, Sva, RIDva, Kva = load_split("val")
Xte, Rte, _, _, Kte = load_split("test")
X_tv = np.concatenate([Xtr, Xva]); R_tv = np.concatenate([Rtr, Rva])
REC_tv = np.concatenate([RIDtr, RIDva + RIDtr.max() + 1])          # recording index in train+val order
K_tv = np.concatenate([Ktr, Kva])
SUBJ_rec = np.concatenate([Str, Sva])
C_tv = np.clip(np.digitize(R_tv, EDGES[1:-1]), 0, K - 1)
X_tv_t = torch.as_tensor(X_tv, dtype=torch.float16, device=DEV)
X_te_t = torch.as_tensor(Xte, dtype=torch.float16, device=DEV)
C_tv_t = torch.as_tensor(C_tv, device=DEV)
K_tv_t = torch.as_tensor(K_tv, device=DEV)
K_te_t = torch.as_tensor(Kte, device=DEV)


def prep(x):
    """(B, 4, 640) uV -> z-scored 200-Hz windows + per-channel log amplitude."""
    x = x.float()
    x = F.interpolate(x, size=N_REVE, mode="linear", align_corners=False)
    m, s = x.mean(-1, keepdim=True), x.std(-1, keepdim=True).clamp_min(1e-3)
    return ((x - m) / s).clamp(-15, 15), torch.log(s.squeeze(-1))


class LoRALinear(nn.Module):
    def __init__(self, base, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scale


class REVEWin(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M.REVE.from_pretrained("brain-bzh/reve-base", n_outputs=K, n_chans=4,
                                               n_times=N_REVE, sfreq=SFREQ, chs_info=None)
        self.backbone.default_pos = self.backbone.get_positions(CH)
        for mod in list(self.backbone.transformer.modules()):
            for cname, child in list(mod.named_children()):
                if cname in ("to_qkv", "to_out") and isinstance(child, nn.Linear):
                    setattr(mod, cname, LoRALinear(child))
        self.norm = nn.LayerNorm(512)
        self.amp = nn.Sequential(nn.Linear(4, 32), nn.GELU())
        self.amp_dev = nn.Sequential(nn.Linear(4, 32), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(3 * 512 + 64, K))

    def embed(self, x):
        """(B, 4, 640) uV -> pooled normalised embedding (B, 512), log amplitude (B, 4)."""
        z, la = prep(x)
        f = self.backbone(z, return_features=True)
        f = f["features"] if isinstance(f, dict) else f
        return self.norm(f.reshape(f.shape[0], -1, f.shape[-1]).mean(1)), la

    def classify(self, h, la, hb, lab):
        """Current embedding / log amplitude and the recording's running means (hb, lab)."""
        return self.head(torch.cat([h, hb, h - hb, self.amp((la - 2.0) / 1.5),
                                    self.amp_dev((la - lab) / 0.5)], -1))


@torch.no_grad()
def embed_all(m, X, bs=512):
    m.eval()
    H, LA = [], []
    for i in range(0, len(X), bs):
        with torch.autocast(DEV, enabled=DEV == "cuda"):
            h, la = m.embed(X[i:i + bs])
        H.append(h.float()); LA.append(la.float())
    return torch.cat(H), torch.cat(LA)


def running_mean(E, k):
    """Causal per-recording running mean (windows 0..k) of rows E; k (n,) window index,
    recordings contiguous and in order (k == 0 starts a recording)."""
    cs = torch.cumsum(E.double(), 0)
    start = torch.nonzero(k == 0).flatten()
    rec_start = start[torch.searchsorted(start, torch.arange(len(k), device=k.device), right=True) - 1]
    prev = torch.where((rec_start > 0)[:, None], cs[(rec_start - 1).clamp(min=0)], torch.zeros_like(cs[:1]))
    return ((cs - prev) / (k[:, None] + 1).double()).float()


AUG = A.Compose([A.SignFlip(probability=0.5), A.TimeReverse(probability=0.5),
                 A.ChannelsDropout(probability=0.2, p_drop=0.25)])


def make_model(seed):
    torch.manual_seed(seed)
    m = REVEWin().to(DEV)
    groups, head = [], (list(m.head.parameters()) + list(m.norm.parameters()) + list(m.amp.parameters())
                        + list(m.amp_dev.parameters()))
    for n, p in m.backbone.named_parameters():
        train = not n.startswith("final_layer") and ("lora_" in n or "norm" in n or n.startswith("ln"))
        p.requires_grad_(train)
        if train:
            groups.append(p)
    return m, [{"params": groups, "lr": 5e-4}, {"params": head, "lr": 1e-3}]


def train(idx, seed):
    m, pg = make_model(seed)
    opt = torch.optim.AdamW(pg, weight_decay=0.05)
    bs = 128
    spe = math.ceil(len(idx) / bs)
    total = EPOCHS * spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / spe) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    idx_t = torch.as_tensor(idx, device=DEV)
    g = torch.Generator(device=DEV).manual_seed(seed)
    for ep in range(EPOCHS):
        t0 = time.time()
        H, LA = embed_all(m, X_tv_t)                      # stale (no-grad) baselines for this epoch
        HB, LAB = running_mean(H, K_tv_t), running_mean(LA, K_tv_t)
        del H, LA
        m.train()
        perm = idx_t[torch.randperm(len(idx_t), device=DEV, generator=g)]
        tot = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            xb, _ = AUG(X_tv_t[b].float(), torch.zeros(len(b), device=DEV))
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                h, la = m.embed(xb)
                out = m.classify(h, la, HB[b], LAB[b])
            loss = F.cross_entropy(out.float(), C_tv_t[b])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(b)
        print(f"  ep {ep} loss {tot / len(idx):.3f} ({time.time() - t0:.0f}s)", flush=True)
    return m


@torch.no_grad()
def logprobs(m, X, k, bs=512):
    """X: whole recordings (contiguous, in order), k their window indices."""
    H, LA = embed_all(m, X)
    HB, LAB = running_mean(H, k), running_mean(LA, k)
    m.eval()
    out = []
    for i in range(0, len(X), bs):
        s = slice(i, i + bs)
        out.append(F.log_softmax(m.classify(H[s], LA[s], HB[s], LAB[s]).float(), -1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main():
    print("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "", "| train+val windows",
          len(X_tv), "| test", len(Xte), flush=True)
    oof = np.zeros((len(X_tv), K), np.float32)
    te_cv = np.zeros((len(Xte), K), np.float32)
    n_splits = 2 if SMOKE else 5
    splitter = (GroupKFold(n_splits).split(np.zeros(len(SUBJ_rec)), groups=SUBJ_rec) if FOLDS == "participant"
                else KFold(n_splits, shuffle=True, random_state=0).split(np.zeros(len(SUBJ_rec))))
    for f, (tr_rec, te_rec) in enumerate(splitter):
        t0 = time.time()
        tr_w = np.flatnonzero(np.isin(REC_tv, tr_rec)); te_w = np.flatnonzero(np.isin(REC_tv, te_rec))
        m = train(tr_w, 100 + f + 1000 * SEED_OFF)
        oof[te_w] = logprobs(m, X_tv_t[te_w], K_tv_t[te_w])   # held-out recordings stay whole and ordered
        te_cv += logprobs(m, X_te_t, K_te_t) / n_splits
        print(f"fold {f}: {len(tr_w)} train windows, {len(te_w)} held out ({time.time() - t0:.0f}s)", flush=True)
        del m
        torch.cuda.empty_cache()
    np.save(OUT / f"{PREFIX}_oof_tv.npy", oof)
    np.save(OUT / f"{PREFIX}_test_cv.npy", te_cv)
    if FOLDS != "participant":           # CV-only run: no full model
        print("ALL DONE", flush=True)
        return
    m = train(np.arange(len(X_tv)), 999 + 1000 * SEED_OFF)
    np.save(OUT / f"{PREFIX}_test_full.npy", logprobs(m, X_te_t, K_te_t))
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in m.state_dict().items()
                if not k.startswith("backbone.final_layer")}, OUT / f"{PREFIX}_full.pt")
    acc = (oof.argmax(1) == C_tv).mean()
    print(f"OOF top-1 class accuracy {acc:.3f}", flush=True)
    json.dump({"edges": EDGES.tolist(), "epochs": EPOCHS}, open(OUT / f"{PREFIX}_meta.json", "w"))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
