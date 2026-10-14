"""Track 03 sleep-onset training on Kaggle GPU (one script, many configs).

Every model is trained with the same metric-aware recipe (see
experiments/RESEARCH.md for the evidence behind each choice):

- Target: 18 latency classes, finer near onset (regression-as-classification,
  Stewart et al. 2023; non-uniform discretisation as in DORN, Fu et al. 2018)
  with SORD soft labels (Diaz & Marathe 2019) encoding ordinal distance.
- Natural-distribution training + post-hoc prior correction at decision time
  (Menon et al. 2021): the prediction is the weighted median of the class
  posterior with bin weights severity_b / prior_b, i.e. the Bayes decision
  for the (weighted) binned MAE.
- Temperature scaling on val (Guo et al. 2017) before decoding.
- Augmentations chosen from Rommel et al. 2022's sleep-staging results:
  TimeReverse, SignFlip, FTSurrogate, small FrequencyShift; ChannelsDropout
  because the Muse cohort has occasional channel dropout. GaussianNoise and
  SmoothTimeMask are excluded (they hurt sleep staging in that study).
- Model selection on val bMAE; val/test probabilities saved for ensembling.

Architectures: AttnSleep (Eldele 2021), U-Sleep (Perslev 2021), DeepSleepNet
(Supratak 2017) applied per channel with shared weights (they are
single-channel stagers), and full fine-tuning of the REVE (El Ouahidi 2025)
and CBraMod (Wang 2025) foundation models with a mean-pooling head, using
REVE's two-stage recipe (linear probe, then full fine-tuning) with Mixup;
plus a LoRA variant of REVE.
"""

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PLAN = json.loads(os.environ.get("SLEEP_PLAN", "null") or "null") or [
    {"arch": "attnsleep", "seeds": [0, 1, 2]},
    {"arch": "usleep", "seeds": [0, 1, 2]},
    {"arch": "deepsleepnet", "seeds": [0, 1, 2]},
    {"arch": "attnsleep", "hard_ce": True, "tag": "_ce", "seeds": [0, 1, 2]},
]
SMOKE = os.environ.get("SLEEP_SMOKE") == "1"   # tiny local CPU check

try:
    import braindecode  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "braindecode==1.8.1", "peft"], check=True)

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

# ------------------------------------------------------------ target space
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


# ------------------------------------------------------------------- data
def load(split):
    d = np.load(DATA / f"{split}.npz")
    X, y = d["X"], d["y"].astype(np.float64)
    if SMOKE:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(y), 192, replace=False)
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


def sord_targets(y, tau):
    """SORD soft labels: softmax of -|y - v_k| / tau over class values."""
    d = -np.abs(y[:, None] - VALUES[None, :]) / tau
    d -= d.max(1, keepdims=True)
    q = np.exp(d)
    return (q / q.sum(1, keepdims=True)).astype(np.float32)


def prep(X, sfreq_out, norm):
    """Resample on device and normalise. Input is already robust-scaled per
    recording by the competition pipeline."""
    x = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    n = int(round(x.shape[-1] * sfreq_out / META["sfreq"]))
    x = F.interpolate(x, size=n, mode="linear", align_corners=False)
    if norm == "zscore":   # organisers' REVE adapter
        x = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)
        x = x.clamp(-15, 15)
    else:
        x = x.clamp(-20, 20)
    return x


# ----------------------------------------------------------------- models
class PerChannel(nn.Module):
    """Apply a single-channel stager to every channel (shared weights) and
    average the logits -> any channel count."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        B, C, T = x.shape
        return self.net(x.reshape(B * C, 1, T)).reshape(B, C, -1).mean(1)


class PooledHead(nn.Module):
    """Foundation-model backbone -> token mean-pool -> LayerNorm -> Linear."""

    def __init__(self, backbone, dim, kind):
        super().__init__()
        self.backbone, self.kind = backbone, kind
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.1),
                                  nn.Linear(dim, K))

    def features(self, x):
        if self.kind == "reve":
            f = self.backbone(x, return_features=True)
            f = f["features"] if isinstance(f, dict) else f
        else:
            f = self.backbone(x)
        return f.reshape(f.shape[0], -1, f.shape[-1]).mean(1)

    def forward(self, x):
        return self.head(self.features(x))


CH_POS = [n.split("-", 1)[0] for n in META["ch_names"]]


def build(arch):
    """Returns (model, sfreq, norm, recipe)."""
    if arch == "attnsleep":
        net = M.AttnSleep(n_chans=1, n_outputs=K, sfreq=100, n_times=500,
                          d_model=16, n_attn_heads=4)
        return PerChannel(net), 100, "clip", "cnn"
    if arch == "usleep":
        net = M.USleep(n_chans=1, n_outputs=K, sfreq=100, n_times=500)
        return PerChannel(net), 100, "clip", "cnn"
    if arch == "deepsleepnet":
        net = M.DeepSleepNet(n_chans=1, n_outputs=K, sfreq=100, n_times=500)
        return PerChannel(net), 100, "clip", "cnn"
    if arch in ("reve", "reve_lora"):
        bb = M.REVE.from_pretrained("brain-bzh/reve-base", n_outputs=K,
                                    n_chans=len(CH_POS), n_times=1000,
                                    sfreq=200, chs_info=None)
        bb.default_pos = bb.get_positions(CH_POS)
        model = PooledHead(bb, 512, "reve")
        if arch == "reve_lora":
            from peft import LoraConfig, inject_adapter_in_model
            cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                             target_modules=["to_qkv", "to_out"])
            model.backbone = inject_adapter_in_model(cfg, model.backbone)
        return model, 200, "zscore", "fm"
    if arch == "cbramod":
        bb = M.CBraMod.from_pretrained("braindecode/cbramod-pretrained",
                                       n_outputs=K, n_chans=len(CH_POS),
                                       n_times=1000, sfreq=200,
                                       return_encoder_output=True)
        return PooledHead(bb, 200, "cbramod"), 200, "clip", "fm"
    raise ValueError(arch)


def augmenter(sfreq):
    return A.Compose([
        A.TimeReverse(probability=0.5),
        A.SignFlip(probability=0.5),
        A.FTSurrogate(probability=0.5, phase_noise_magnitude=1.0,
                      channel_indep=False),
        A.FrequencyShift(probability=0.5, sfreq=sfreq, max_delta_freq=0.3),
        A.ChannelsDropout(probability=0.3, p_drop=0.2),
    ])


# --------------------------------------------------------------- training
@torch.no_grad()
def logits_of(model, x, bs=512):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast(DEV, enabled=DEV == "cuda"):
            out.append(model(x[i:i + bs]).float())
    return torch.cat(out)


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


def run(cfg, seed):
    arch = cfg["arch"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, sfreq, norm, recipe = build(arch)
    model = model.to(DEV)
    xtr, xva, xte = (prep(X, sfreq, norm) for X in (Xtr, Xva, Xte))
    qtr = torch.as_tensor(sord_targets(ytr, cfg.get("tau", 20.0)), device=DEV)
    if cfg.get("hard_ce"):
        qtr = F.one_hot(torch.as_tensor(to_class(ytr), device=DEV), K).float()
    aug = augmenter(sfreq)
    bs = cfg.get("bs", 128)
    steps_per_ep = int(np.ceil(len(ytr) / bs))
    epochs = 2 if SMOKE else cfg.get("epochs", 40 if recipe == "cnn" else 15)
    lp_epochs = 0 if (recipe == "cnn" or arch == "reve_lora") else \
        (1 if SMOKE else cfg.get("lp_epochs", 2))
    mixup = cfg.get("mixup", 0.2 if recipe == "fm" else 0.0)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")

    def make_opt(stage):
        if recipe == "cnn":
            params = [{"params": model.parameters(), "lr": cfg.get("lr", 1e-3)}]
        elif stage == "lp":
            for p in model.backbone.parameters():
                p.requires_grad_(False)
            params = [{"params": model.head.parameters(), "lr": 1e-3}]
        else:
            if arch == "reve_lora":
                for n, p in model.backbone.named_parameters():
                    p.requires_grad_("lora_" in n)
            else:
                for p in model.backbone.parameters():
                    p.requires_grad_(True)
            params = [
                {"params": [p for p in model.backbone.parameters()
                            if p.requires_grad],
                 "lr": cfg.get("lr_backbone", 5e-5 if arch != "reve_lora" else 5e-4)},
                {"params": model.head.parameters(), "lr": cfg.get("lr_head", 1e-3)},
            ]
        return torch.optim.AdamW(params, weight_decay=cfg.get("wd", 0.05 if recipe == "fm" else 1e-3))

    def train_stage(stage, n_ep, history, best):
        opt = make_opt(stage)
        total = n_ep * steps_per_ep
        warm = steps_per_ep
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) *
            0.5 * (1 + np.cos(np.pi * min(1.0, s / total))))
        for ep in range(n_ep):
            model.train()
            t0, tot = time.time(), 0.0
            perm = torch.randperm(len(ytr), device=DEV)
            for i in range(0, len(perm), bs):
                idx = perm[i:i + bs]
                xb, qb = xtr[idx], qtr[idx]
                # braindecode transforms carry (X, y); targets are unchanged
                # by every augmentation used here.
                xb, _ = aug(xb, torch.zeros(len(idx), device=DEV))
                if mixup > 0:
                    lam = float(np.random.beta(mixup, mixup))
                    j = torch.randperm(len(idx), device=DEV)
                    xb = lam * xb + (1 - lam) * xb[j]
                    qb = lam * qb + (1 - lam) * qb[j]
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
            pv = F.softmax(logits_of(model, xva), -1).cpu().numpy()
            v = bmae(yva, decode(pv, VALUES, W_BMAE))
            history.append({"stage": stage, "epoch": ep, "loss": tot / len(ytr),
                            "val_bmae": v, "sec": time.time() - t0})
            mark = ""
            if v < best["v"]:
                best.update(v=v, state=copy.deepcopy(
                    {k: t.detach().cpu() for k, t in model.state_dict().items()}),
                    where=f"{stage}{ep}")
                mark = " *"
            print(f"  [{arch} s{seed}] {stage} ep {ep:2d} loss {tot/len(ytr):.3f} "
                  f"val bMAE {v:6.1f} ({time.time()-t0:.0f}s){mark}", flush=True)

    history, best = [], {"v": 1e9}
    if lp_epochs:
        train_stage("lp", lp_epochs, history, best)
    train_stage("ft", epochs, history, best)

    model.load_state_dict(best["state"])
    lv, lt = logits_of(model, xva), logits_of(model, xte)
    T = fit_temperature(lv, to_class(yva))
    pv = F.softmax(lv / T, -1).cpu().numpy()
    pt = F.softmax(lt / T, -1).cpu().numpy()
    tag = f"{arch}{cfg.get('tag', '')}_s{seed}"
    res = {
        "tag": tag, "arch": arch, "seed": seed, "cfg": cfg, "best": best["where"],
        "temperature": T,
        "val_bmae": bmae(yva, decode(pv, VALUES, W_BMAE)),
        "test_bmae": bmae(yte, decode(pt, VALUES, W_BMAE)),
        "test_wbmae": bmae(yte, decode(pt, VALUES, W_SEV), SEVERITY),
        "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
        "history": history,
    }
    np.save(OUT / f"proba_{tag}_val.npy", pv.astype(np.float32))
    np.save(OUT / f"proba_{tag}_test.npy", pt.astype(np.float32))
    torch.save(best["state"], OUT / f"weights_{tag}.pt")
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(f"== {tag}: val {res['val_bmae']:.1f} | test bMAE {res['test_bmae']:.1f} "
          f"W-bMAE {res['test_wbmae']:.1f} | T={T:.2f} best={best['where']}",
          flush=True)
    del model
    torch.cuda.empty_cache() if DEV == "cuda" else None
    return res


if __name__ == "__main__":
    print("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "",
          "| data", DATA, "| train", Xtr.shape, flush=True)
    np.save(OUT / "class_values.npy", VALUES)
    for cfg in PLAN:
        for seed in cfg.get("seeds", [0]):
            try:
                run(cfg, seed)
            except Exception as e:  # keep going with the rest of the plan
                import traceback
                traceback.print_exc()
                with open(OUT / "results.jsonl", "a") as f:
                    f.write(json.dumps({"tag": f"{cfg['arch']}_s{seed}",
                                        "error": repr(e)}) + "\n")
    print("ALL DONE", flush=True)
