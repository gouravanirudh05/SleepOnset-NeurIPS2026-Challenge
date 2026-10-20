"""Muse sleep onset: pretrained EEG encoder + causal GRU over the last L windows (Kaggle GPU).

Every 5-s window (TP9, AF7, AF8, TP10; 128 Hz -> 200 Hz, z-scored per channel,
plus the channels' log amplitude) is encoded by a pretrained EEG foundation
model (REVE-base with LoRA, or CBraMod fully fine-tuned). A causal GRU reads
the embeddings of the last ``L`` windows and predicts, at every window, the
21-class uncapped remaining time. Encoder and GRU are trained end to end on
chunks of consecutive windows, so each encoded window feeds up to ``L``
predictions. At inference the GRU is re-run over the last ``L`` embeddings
(a sliding context), which is what training saw at every chunk position.

No elapsed time or phase input: the causal GRU in ``muse/`` stacks these
per-window log-probabilities with the hand-made features and time.

- 5 participant-grouped folds over train+val (same folds and recording order
  as ``muse/cv_gru.py``); inside each fold 10% of the training participants
  pick the epoch (held-out NLL); out-of-fold log-probabilities for every
  train/val window, and the fold average for test;
- one model on all train+val for the median picked epoch: test
  log-probabilities and weights for the submission.
"""

import copy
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
from sklearn.model_selection import GroupKFold
from torch import nn
import braindecode.models as M

ENC = "reve"            # "reve" | "cbramod"
L = 36                  # context windows (3 min)
MAX_EPOCHS = 8
SEED = 0
SEEDS = [SEED]          # several seeds run one after the other (outputs tagged _s<seed> for seed >= 2)
SMOKE = os.environ.get("SLEEP_SMOKE") == "1"
if SMOKE:
    MAX_EPOCHS = 1
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(os.environ.get("SLEEP_OUT", "./out"))
OUT.mkdir(parents=True, exist_ok=True)
CH = ["TP9", "AF7", "AF8", "TP10"]
WIN, SFREQ, N_RS = 640, 200, 1000
EDGES = np.array([0, 10, 20, 30, 40, 55, 70, 90, 120, 160, 200, 250, 300, 375, 450, 525,
                  600, 750, 900, 1100, 1350, 1801.0])
K = len(EDGES) - 1
CHUNKS_PER_STEP = max(1, {"reve": 144, "cbramod": 288}[ENC] // L)
TAG = f"ctx_{ENC}" if L == 36 else f"ctx_{ENC}{L}"


def tag_of(seed):
    return TAG + (f"_s{seed}" if seed >= 2 else "")


def find_data():
    for root in [Path("/kaggle/input"), Path(os.environ.get("SLEEP_DATA", "."))]:
        hits = sorted(root.rglob("feat_train.npy")) if root.exists() else []
        if hits:
            return hits[0].parent
    raise FileNotFoundError("data not found")


DATA = find_data()


def load_split(s):
    d = np.load(DATA / f"{s}.npz")
    sig = d["sig"]
    X, R, subj, nwin = [], [], [], []
    y = d["y"].astype(np.float64)
    a = 0
    for i, (o, n) in enumerate(zip(d["rec_off"], d["rec_n"])):
        n = int(n)
        if SMOKE and i >= 12:
            break
        X.append(np.ascontiguousarray(sig[:, o:o + n * WIN].reshape(4, n, WIN).transpose(1, 0, 2)))
        R.append(y[a + n - 1] + 5.0 * (n - 1 - np.arange(n)))
        subj.append(int(d["rec_subject"][i])); nwin.append(n)
        a += n
    return np.concatenate(X), np.concatenate(R), np.array(subj), np.array(nwin)


Xtr, Rtr, Str, Ntr = load_split("train")
Xva, Rva, Sva, Nva = load_split("val")
Xte, _, _, Nte = load_split("test")
X_tv = np.concatenate([Xtr, Xva]); R_tv = np.concatenate([Rtr, Rva])
SUBJ_rec = np.concatenate([Str, Sva])
N_tv = np.concatenate([Ntr, Nva])
START_tv = np.concatenate([[0], np.cumsum(N_tv)[:-1]])          # first window of each recording
START_te = np.concatenate([[0], np.cumsum(Nte)[:-1]])
C_tv = np.clip(np.digitize(R_tv, EDGES[1:-1]), 0, K - 1)
X_tv_t = torch.as_tensor(X_tv, dtype=torch.float16, device=DEV)
X_te_t = torch.as_tensor(Xte, dtype=torch.float16, device=DEV)
C_tv_t = torch.as_tensor(C_tv, device=DEV)
del Xtr, Xva


def prep(x):
    """(B, 4, 640) uV -> z-scored 200-Hz windows + per-channel log amplitude."""
    x = x.float()
    x = F.interpolate(x, size=N_RS, mode="linear", align_corners=False)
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


class Encoder(nn.Module):
    """One window -> embedding (pretrained backbone + log-amplitude MLP)."""

    def __init__(self):
        super().__init__()
        if ENC == "reve":
            self.backbone = M.REVE.from_pretrained("brain-bzh/reve-base", n_outputs=K, n_chans=4,
                                                   n_times=N_RS, sfreq=SFREQ, chs_info=None)
            self.backbone.default_pos = self.backbone.get_positions(CH)
            for mod in list(self.backbone.transformer.modules()):
                for cname, child in list(mod.named_children()):
                    if cname in ("to_qkv", "to_out") and isinstance(child, nn.Linear):
                        setattr(mod, cname, LoRALinear(child))
            d = 512
        else:
            self.backbone = M.CBraMod.from_pretrained("braindecode/cbramod-pretrained", n_outputs=K,
                                                      n_chans=4, n_times=N_RS, sfreq=SFREQ)
            d = 4 * 200
        self.norm = nn.LayerNorm(d)
        self.amp = nn.Sequential(nn.Linear(4, 32), nn.GELU())
        self.dim = d + 32

    def forward(self, x):
        z, la = prep(x)
        f = self.backbone(z, return_features=True)
        f = f["features"] if isinstance(f, dict) else f
        if ENC == "reve":
            h = f.reshape(f.shape[0], -1, f.shape[-1]).mean(1)
        else:                                   # (B, 4, patches, 200): pool patches, keep channels
            h = f.mean(2).flatten(1)
        return torch.cat([self.norm(h), self.amp((la - 2.0) / 1.5)], -1)


class CtxModel(nn.Module):
    def __init__(self, hid=192):
        super().__init__()
        self.enc = Encoder()
        self.proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(self.enc.dim, hid), nn.GELU())
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hid, K))

    def embed(self, x):
        return self.proj(self.enc(x))

    def temporal(self, e):                       # (B, T, hid) -> (B, T, K) logits
        return self.head(self.gru(e)[0])


def make_model(seed):
    torch.manual_seed(seed)
    m = CtxModel().to(DEV)
    bb, rest = [], []
    for n, p in m.named_parameters():
        if n.startswith("enc.backbone."):
            n2 = n[len("enc.backbone."):]
            if ENC == "reve":
                train = not n2.startswith("final_layer") and ("lora_" in n2 or "norm" in n2 or n2.startswith("ln"))
            else:
                train = not n2.startswith("final_layer")
            p.requires_grad_(train)
            if train:
                bb.append(p)
        else:
            rest.append(p)
    lr_bb = 5e-4 if ENC == "reve" else 1e-4
    return m, [{"params": bb, "lr": lr_bb}, {"params": rest, "lr": 1e-3}]


def make_chunks(recs, rng):
    """Tile each recording (start, n) into chunks of <= L windows with a random phase."""
    out = []
    for s, n in recs:
        o = int(rng.integers(0, L))
        for a in range(-o, n, L):
            lo, hi = max(a, 0), min(a + L, n)
            if hi > lo:
                out.append((s + lo, hi - lo))
    rng.shuffle(out)
    return out


def augment(x, ln):
    """Per-chunk sign flip and channel loss (same for every window of a chunk)."""
    B = len(ln)
    sign = torch.where(torch.rand(B, 4, device=DEV) < 0.5, -1.0, 1.0)
    drop = (torch.rand(B, 1, device=DEV) < 0.2) & (torch.rand(B, 4, device=DEV) < 0.25)
    g = sign * (~drop).float()
    rep = torch.repeat_interleave(g, torch.as_tensor(ln, device=DEV), 0)
    return x * rep[:, :, None]


def batch_forward(m, idx, ln, train):
    x = X_tv_t[idx].float()
    if train:
        x = augment(x, ln)
    with torch.autocast("cuda", enabled=DEV == "cuda"):
        e = m.embed(x)
    B = len(ln)
    pad = torch.zeros(B, L, e.shape[-1], device=DEV, dtype=e.dtype)
    rows = torch.repeat_interleave(torch.arange(B, device=DEV), torch.as_tensor(ln, device=DEV))
    cols = torch.cat([torch.arange(n, device=DEV) for n in ln])
    pad[rows, cols] = e
    with torch.autocast("cuda", enabled=DEV == "cuda"):
        logits = m.temporal(pad)
    return logits[rows, cols].float()


@torch.no_grad()
def predict(m, X, recs, bs=512):
    """Exact streaming inference: at window k the GRU reads windows max(0, k-L+1)..k."""
    m.eval()
    out = []
    for s, n in recs:
        es = []
        for i in range(s, s + n, bs):
            with torch.autocast("cuda", enabled=DEV == "cuda"):
                es.append(m.embed(X[i:min(i + bs, s + n)]).float())
        e = torch.cat(es)
        lp = torch.empty(n, K, device=DEV)
        h = min(n, L)
        lp[:h] = m.temporal(e[None, :h])[0].float()
        if n > L:
            ctx = e.unfold(0, L, 1).permute(0, 2, 1)          # (n-L+1, L, hid): ctx[j] = e[j:j+L]
            for j in range(0, len(ctx), 1024):
                lp[L - 1 + j:L - 1 + j + len(ctx[j:j + 1024])] = m.temporal(ctx[j:j + 1024])[:, -1].float()
        out.append(F.log_softmax(lp, -1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def nll(lp, idx):
    return float(-lp[np.arange(len(idx)), C_tv[idx]].mean())


def win_index(recs):
    return np.concatenate([np.arange(s, s + n) for s, n in recs])


STUCK = {"reve": 2.75, "cbramod": 9.0}[ENC]     # train loss after 3 epochs: REVE runs above it plateau


def train(recs, seed, val_recs=None, epochs=MAX_EPOCHS):
    """Train; a run whose loss is still above STUCK after 3 epochs restarts with a new seed (max 2)."""
    for attempt in range(3):
        out = train_once(recs, seed + 7919 * attempt, val_recs, epochs, check=attempt < 2)
        if out is not None:
            return out
        print(f"  stuck (train loss > {STUCK} after 3 epochs): restarting with a new seed", flush=True)
        torch.cuda.empty_cache()


def train_once(recs, seed, val_recs, epochs, check):
    m, pg = make_model(seed)
    opt = torch.optim.AdamW(pg, weight_decay=0.05)
    rng = np.random.default_rng(seed)
    n_win = sum(n for _, n in recs)
    spe = math.ceil(n_win / (CHUNKS_PER_STEP * L * 0.9))
    total = MAX_EPOCHS * spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / spe) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    params = [p for g in pg for p in g["params"]]
    best, curve = (math.inf, -1, None), []
    vidx = win_index(val_recs) if val_recs else None
    for ep in range(epochs):
        m.train()
        t0 = time.time()
        chunks = make_chunks(recs, rng)
        tot, cnt = 0.0, 0
        for i in range(0, len(chunks), CHUNKS_PER_STEP):
            b = chunks[i:i + CHUNKS_PER_STEP]
            ln = [n for _, n in b]
            idx = torch.as_tensor(np.concatenate([np.arange(s, s + n) for s, n in b]), device=DEV)
            logits = batch_forward(m, idx, ln, True)
            loss = F.cross_entropy(logits, C_tv_t[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(idx); cnt += len(idx)
        msg = f"  ep {ep} loss {tot / cnt:.3f}"
        if val_recs:
            v = nll(predict(m, X_tv_t, val_recs), vidx)
            curve.append(v)
            msg += f" | inner-val NLL {v:.4f}"
            if v < best[0]:
                best = (v, ep, {k: t.detach().clone() for k, t in m.state_dict().items()})
        print(msg + f" ({time.time() - t0:.0f}s)", flush=True)
        if check and ep == 2 and epochs > 3 and tot / cnt > STUCK:
            return None
    if val_recs:
        m.load_state_dict(best[2])
        return m, best[1], curve
    return m, epochs - 1, curve


def main(SEED=SEED):
    print("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "", "| encoder", ENC, "| L", L,
          "| train+val windows", len(X_tv), "| test", len(Xte), flush=True)
    rec_tv = list(zip(START_tv.tolist(), N_tv.tolist()))
    rec_te = list(zip(START_te.tolist(), Nte.tolist()))
    oof = np.zeros((len(X_tv), K), np.float32)
    te_cv = np.zeros((len(Xte), K), np.float32)
    n_splits = 2 if SMOKE else 5
    picked, curves = [], []
    for f, (tr_rec, te_rec) in enumerate(GroupKFold(n_splits).split(np.zeros(len(SUBJ_rec)), groups=SUBJ_rec)):
        t0 = time.time()
        subj = np.unique(SUBJ_rec[tr_rec])
        inner = set(np.random.default_rng(100 + f).choice(subj, max(1, len(subj) // 10), replace=False).tolist())
        fit = [rec_tv[r] for r in tr_rec if SUBJ_rec[r] not in inner]
        val = [rec_tv[r] for r in tr_rec if SUBJ_rec[r] in inner]
        held = [rec_tv[r] for r in te_rec]
        m, ep, curve = train(fit, SEED * 1000 + 100 + f, val)
        hidx = win_index(held)
        oof[hidx] = predict(m, X_tv_t, held)
        te_cv += predict(m, X_te_t, rec_te) / n_splits
        picked.append(ep); curves.append(curve)
        print(f"fold {f}: picked epoch {ep}, held-out NLL {nll(oof[hidx], hidx):.4f} "
              f"acc {(oof[hidx].argmax(1) == C_tv[hidx]).mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
        del m
        torch.cuda.empty_cache()
    tag = tag_of(SEED)
    np.save(OUT / f"{tag}_oof_tv.npy", oof)
    np.save(OUT / f"{tag}_test_cv.npy", te_cv)
    allw = np.arange(len(X_tv))
    print(f"OOF NLL {nll(oof, allw):.4f} acc {(oof.argmax(1) == C_tv).mean():.3f}", flush=True)
    n_ep = int(np.median(picked)) + 1
    m, _, _ = train(rec_tv, SEED * 1000 + 999, None, n_ep)
    np.save(OUT / f"{tag}_test_full.npy", predict(m, X_te_t, rec_te))
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in m.state_dict().items()
                if not k.startswith("enc.backbone.final_layer")}, OUT / f"{tag}_full.pt")
    json.dump({"edges": EDGES.tolist(), "enc": ENC, "L": L, "max_epochs": MAX_EPOCHS, "picked": picked,
               "full_epochs": n_ep, "curves": curves, "oof_nll": nll(oof, allw)},
              open(OUT / f"{tag}_meta.json", "w"))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    for s_ in SEEDS:
        main(s_)
