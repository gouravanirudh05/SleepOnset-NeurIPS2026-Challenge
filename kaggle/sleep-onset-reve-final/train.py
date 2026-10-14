"""Final REVE run for Track 03: fixed-schedule soups, train vs train+val.

A (control): LP 2 ep -> FT 4 ep on TRAIN, final weights, 5 seeds from one
shared LP head, uniform soup; temperature fitted on VAL; test reported.
B (final):   same recipe on TRAIN+VAL (62 subjects); temperature taken from
A (same recipe, held-out calibration); test reported, never used to choose.

Round-2 notes kept below for reference.

Round 2: REVE fine-tuning refinements for Track 03 (Kaggle GPU).

Round 1 showed full fine-tuning of REVE-base is the strongest model
(test bMAE 110-117) but validation peaks after 2-6 of 15 epochs. Changes,
each with its basis (see experiments/RESEARCH.md):

- Shorter schedule (8 FT epochs) - round-1 validation curves.
- Layer-wise learning-rate decay (discriminative fine-tuning: Howard &
  Ruder 2018; BEiT, Bao et al. 2022).
- One shared linear-probe head (LP-FT; REVE's two-stage recipe), then every
  seed fine-tunes from that same initialisation, so their weights can be
  averaged: uniform and greedy model soups (Wortsman et al., ICML 2022;
  REVE reports +1.5% from souping).
- Optional amplitude side input: per-window z-scoring removes absolute
  power, which changes across sleep onset (Ogilvie 2001); the per-channel
  log-std (pooled over channels) is fed to the head.
- LoRA on the attention projections (QKVO, as in the REVE paper),
  implemented directly (peft failed on Kaggle's torchao), with norms trainable
  (EEG-FM-Bench: adaptation concentrates in embedding/normalisation layers).

Same target space, SORD labels, augmentations, temperature scaling and
weighted-median decoding as round 1.
"""

import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

PLAN = json.loads(os.environ.get("SLEEP_PLAN", "null") or "null") or [
    {"name": "final_train", "trainval": False, "seeds": [0, 1, 2, 3, 4]},
    {"name": "final_trainval", "trainval": True, "seeds": [0, 1, 2, 3, 4]},
]
SMOKE = os.environ.get("SLEEP_SMOKE") == "1"

try:
    import braindecode  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "braindecode==1.8.1"], check=True)

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
import braindecode.augmentation as A
import braindecode.models as M

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() \
    else Path(os.environ.get("SLEEP_OUT", "./kaggle_out"))
OUT.mkdir(parents=True, exist_ok=True)


def find_data():
    for root in [Path("/kaggle/input"), Path(os.environ.get("SLEEP_DATA", "."))]:
        hits = sorted(root.rglob("train.npz")) if root.exists() else []
        if hits:
            return hits[0].parent
    raise FileNotFoundError("train.npz not found")


DATA = find_data()
META = json.loads((DATA / "meta.json").read_text())
CH_POS = [n.split("-", 1)[0] for n in META["ch_names"]]
SFREQ = 200

BIN_EDGES = np.array([0.0, 40.0, 90.0, 300.0, 600.0])
SEVERITY = np.array([10.0, 5.0, 3.0, 1.0])
CLASS_EDGES = np.array([0, 10, 20, 30, 40, 55, 70, 90, 120, 150, 200, 250,
                        300, 360, 420, 480, 540, 599.5, 601.0])


def bin_index(y):
    return np.clip(np.digitize(y, BIN_EDGES[1:-1]), 0, 3)


def to_class(y):
    return np.clip(np.digitize(y, CLASS_EDGES[1:-1]), 0, len(CLASS_EDGES) - 2)


def bmae(y, p, w=None):
    idx, err = bin_index(y), np.abs(np.asarray(p) - y)
    maes = np.array([err[idx == b].mean() for b in range(4)])
    w = np.ones(4) if w is None else np.asarray(w, float)
    return float((maes * w).sum() / w.sum())


def decode(proba, values, binw):
    w = proba * binw[bin_index(values)][None, :]
    order = np.argsort(values)
    v, w = values[order], w[:, order]
    cw = np.cumsum(w, 1)
    return v[np.argmax(cw >= cw[:, -1:] / 2.0, axis=1)]


def load(split):
    d = np.load(DATA / f"{split}.npz")
    X, y = d["X"], d["y"].astype(np.float64)
    if SMOKE:
        idx = np.random.default_rng(0).choice(len(y), 192, replace=False)
        X, y = X[idx], y[idx]
    return X, y


Xtr, ytr = load("train")
Xva, yva = load("val")
Xte, yte = load("test")
VALUES = np.array([np.median(ytr[to_class(ytr) == k])
                   if np.any(to_class(ytr) == k) else
                   (CLASS_EDGES[k] + CLASS_EDGES[k + 1]) / 2
                   for k in range(len(CLASS_EDGES) - 1)])
VALUES[-1] = 600.0
PRIOR = np.bincount(bin_index(ytr), minlength=4) / len(ytr)
W_BMAE, W_SEV = 1.0 / PRIOR, SEVERITY / PRIOR
K = len(VALUES)


def sord_targets(y, tau=20.0):
    d = -np.abs(y[:, None] - VALUES[None, :]) / tau
    d -= d.max(1, keepdims=True)
    q = np.exp(d)
    return (q / q.sum(1, keepdims=True)).astype(np.float32)


def prep(X):
    """Resample to 200 Hz; the model z-scores internally."""
    x = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    n = int(round(x.shape[-1] * SFREQ / META["sfreq"]))
    x = F.interpolate(x, size=n, mode="linear", align_corners=False)
    return x.clamp(-20, 20)


xtr, xva, xte = prep(Xtr), prep(Xva), prep(Xte)
qtr = torch.as_tensor(sord_targets(ytr), device=DEV)
TRAIN = {"x": xtr, "q": qtr, "n": len(ytr)}


def set_train(trainval):
    if trainval:
        TRAIN.update(x=torch.cat([xtr, xva]),
                     q=torch.as_tensor(sord_targets(np.concatenate([ytr, yva])), device=DEV),
                     n=len(ytr) + len(yva))
    else:
        TRAIN.update(x=xtr, q=qtr, n=len(ytr))


# ------------------------------------------------------------------ model
class LoRALinear(nn.Module):
    """y = W x + (B A x) * alpha / r  (Hu et al., ICLR 2022)."""

    def __init__(self, base, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_A.t()
                               @ self.lora_B.t()) * self.scale


class REVESleep(nn.Module):
    def __init__(self, amp, lora):
        super().__init__()
        self.backbone = M.REVE.from_pretrained(
            "brain-bzh/reve-base", n_outputs=K, n_chans=len(CH_POS),
            n_times=int(round(Xtr.shape[-1] * SFREQ / META["sfreq"])),
            sfreq=SFREQ, chs_info=None)
        self.backbone.default_pos = self.backbone.get_positions(CH_POS)
        if lora:
            for mod in list(self.backbone.transformer.modules()):
                for cname, child in list(mod.named_children()):
                    if cname in ("to_qkv", "to_out") and isinstance(child, nn.Linear):
                        setattr(mod, cname, LoRALinear(child))
        self.amp = amp
        self.norm = nn.LayerNorm(512)
        # standardisation of the 2 amplitude features (set from train data)
        self.register_buffer("amp_mu", torch.zeros(2))
        self.register_buffer("amp_sd", torch.ones(2))
        self.head = nn.Sequential(nn.Dropout(0.1),
                                  nn.Linear(512 + (2 if amp else 0), K))

    @staticmethod
    def amp_feats(s):
        ls = torch.log(s.squeeze(-1))                       # (B, C)
        return torch.stack([ls.mean(1), ls.std(1, unbiased=False)], -1)

    def forward(self, x):
        m = x.mean(-1, keepdim=True)
        s = x.std(-1, keepdim=True).clamp_min(1e-6)
        z = ((x - m) / s).clamp(-15, 15)
        f = self.backbone(z, return_features=True)
        f = f["features"] if isinstance(f, dict) else f
        h = self.norm(f.reshape(f.shape[0], -1, f.shape[-1]).mean(1))
        if self.amp:
            a = (self.amp_feats(s) - self.amp_mu) / self.amp_sd
            h = torch.cat([h, a], -1)
        return self.head(h)


def build(cfg):
    model = REVESleep(cfg.get("amp", False), cfg.get("lora", False)).to(DEV)
    if cfg.get("amp"):
        s = xtr.std(-1, keepdim=True).clamp_min(1e-6)
        a = REVESleep.amp_feats(s)
        model.amp_mu.copy_(a.mean(0))
        model.amp_sd.copy_(a.std(0) + 1e-6)
    return model


AUG = A.Compose([
    A.TimeReverse(probability=0.5),
    A.SignFlip(probability=0.5),
    A.FTSurrogate(probability=0.5, phase_noise_magnitude=1.0, channel_indep=False),
    A.FrequencyShift(probability=0.5, sfreq=SFREQ, max_delta_freq=0.3),
    A.ChannelsDropout(probability=0.3, p_drop=0.2),
])


@torch.no_grad()
def logits_of(model, x, bs=512):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast(DEV, enabled=DEV == "cuda"):
            out.append(model(x[i:i + bs]).float())
    return torch.cat(out)


def val_score(model):
    pv = F.softmax(logits_of(model, xva), -1).cpu().numpy()
    return bmae(yva, decode(pv, VALUES, W_BMAE))


def fit_temperature(logits, y_cls):
    t = torch.zeros(1, device=logits.device, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=100)
    target = torch.as_tensor(y_cls, device=logits.device)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / t.exp(), target)
        loss.backward()
        return loss
    opt.step(closure)
    return float(t.exp())


def param_groups(model, cfg, stage):
    """Head-only for LP; layer-wise decayed LRs (or LoRA+norms) for FT."""
    head = list(model.head.parameters()) + list(model.norm.parameters())
    if stage == "lp":
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        return [{"params": head, "lr": 1e-3}]
    lora = cfg.get("lora", False)
    base_lr = cfg.get("lr", 5e-4 if lora else 5e-5)
    decay = cfg.get("llrd", 1.0 if lora else 0.85)
    n_layers = len(model.backbone.transformer.layers)
    groups = []
    for n, p in model.backbone.named_parameters():
        if n.startswith("final_layer"):
            p.requires_grad_(False)
            continue
        if lora:
            train = "lora_" in n or "norm" in n or n.startswith("ln")
        else:
            train = True
        p.requires_grad_(train)
        if not train:
            continue
        if n.startswith("transformer.layers."):
            scale = decay ** (n_layers - 1 - int(n.split(".")[2]))
        elif n.startswith(("to_patch_embedding", "fourier4d", "mlp4d")):
            scale = decay ** n_layers
        else:
            scale = 1.0
        groups.append({"params": [p], "lr": base_lr * scale})
    groups.append({"params": head, "lr": cfg.get("lr_head", 1e-3)})
    return groups


def train(model, cfg, stage, n_ep, seed, log):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.AdamW(param_groups(model, cfg, stage),
                            weight_decay=cfg.get("wd", 0.05))
    bs = cfg.get("bs", 128)
    spe = int(np.ceil(TRAIN["n"] / bs))
    total, warm = n_ep * spe, spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) *
        0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    mix = cfg.get("mixup", 0.2)
    best = {"v": 1e9}
    for ep in range(n_ep):
        model.train()
        t0, tot = time.time(), 0.0
        perm = torch.randperm(TRAIN["n"], device=DEV)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb, _ = AUG(TRAIN["x"][idx], torch.zeros(len(idx), device=DEV))
            qb = TRAIN["q"][idx]
            if mix > 0:
                lam = float(np.random.beta(mix, mix))
                j = torch.randperm(len(idx), device=DEV)
                xb, qb = lam * xb + (1 - lam) * xb[j], lam * qb + (1 - lam) * qb[j]
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                out = model(xb)
            loss = torch.sum(-qb * F.log_softmax(out.float(), -1), -1).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(idx)
        v = float("nan") if cfg.get("trainval") else val_score(model)
        mark = ""
        best = {"v": v, "ep": ep, "state": {k: t.detach().cpu().clone()
                                            for k, t in model.state_dict().items()}}
        log.append({"stage": stage, "seed": seed, "epoch": ep, "loss": tot / TRAIN["n"],
                    "val_bmae": v, "sec": time.time() - t0})
        print(f"  [{cfg['name']} s{seed}] {stage} ep {ep} loss {tot/TRAIN['n']:.3f} "
              f"val {v:6.1f} ({time.time()-t0:.0f}s) [final-state]", flush=True)
    return best


FITTED_T = {}


def evaluate_and_save(model, tag, cfg, extra, save_weights=True):
    lv, lt = logits_of(model, xva), logits_of(model, xte)
    if cfg.get("trainval"):
        T = FITTED_T.get("final_train_uniformsoup", 0.9)   # A's calibration
    else:
        T = fit_temperature(lv, to_class(yva))
        FITTED_T[tag] = T
    pv = F.softmax(lv / T, -1).cpu().numpy()
    pt = F.softmax(lt / T, -1).cpu().numpy()
    res = {"tag": tag, "arch": "reve", "cfg": cfg, "temperature": T,
           "val_bmae": bmae(yva, decode(pv, VALUES, W_BMAE)),
           "test_bmae": bmae(yte, decode(pt, VALUES, W_BMAE)),
           "test_wbmae": bmae(yte, decode(pt, VALUES, W_SEV), SEVERITY),
           "params_M": sum(p.numel() for p in model.parameters()) / 1e6, **extra}
    np.save(OUT / f"proba_{tag}_val.npy", pv.astype(np.float32))
    np.save(OUT / f"proba_{tag}_test.npy", pt.astype(np.float32))
    if save_weights:
        torch.save({k: (v.half() if v.is_floating_point() else v)
                    for k, v in model.state_dict().items()},
                   OUT / f"weights_{tag}.pt")
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(f"== {tag}: val {res['val_bmae']:.1f} | test bMAE {res['test_bmae']:.1f} "
          f"W-bMAE {res['test_wbmae']:.1f} | T={T:.2f}", flush=True)
    return res


def soup(model, states, weights=None):
    weights = weights or [1.0 / len(states)] * len(states)
    avg = {}
    for k in states[0]:
        if states[0][k].is_floating_point():
            avg[k] = sum(w * s[k].float() for w, s in zip(weights, states))
        else:
            avg[k] = states[0][k]
    model.load_state_dict(avg)
    return model


def run_group(cfg):
    name = cfg["name"]
    lp_ep = 1 if SMOKE else cfg.get("lp_epochs", 2)
    ft_ep = 1 if SMOKE else cfg.get("ft_epochs", 4)
    set_train(cfg.get("trainval", False))
    log = []
    # 1. Shared linear probe (one head for every seed -> soup-compatible).
    torch.manual_seed(1000)
    model = build(cfg)
    init_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    if not cfg.get("lora"):
        lp = train(model, cfg, "lp", lp_ep, 1000, log)
        init_state = lp["state"]
    # 2. Fine-tune every seed from the same initialisation.
    seed_states, seed_vals = [], []
    for seed in cfg["seeds"]:
        model.load_state_dict(init_state)
        best = train(model, cfg, "ft", ft_ep, seed, log)
        model.load_state_dict(best["state"])
        evaluate_and_save(model, f"{name}_s{seed}", cfg,
                          {"seed": seed, "best_epoch": best["ep"]},
                          save_weights=False)
        seed_states.append(best["state"])
        seed_vals.append(best["v"])
    # 3. Uniform soup of the final weights (Wortsman et al. 2022).
    soup(model, seed_states)
    evaluate_and_save(model, f"{name}_uniformsoup", cfg,
                      {"members": cfg["seeds"]})
    with open(OUT / f"log_{name}.json", "w") as f:
        json.dump(log, f)
    del model
    if DEV == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    print("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "",
          "| train", Xtr.shape, flush=True)
    np.save(OUT / "class_values.npy", VALUES)
    for cfg in PLAN:
        try:
            run_group(cfg)
        except Exception as e:
            import traceback
            traceback.print_exc()
            with open(OUT / "results.jsonl", "a") as f:
                f.write(json.dumps({"tag": cfg["name"], "error": repr(e)}) + "\n")
    print("ALL DONE", flush=True)
