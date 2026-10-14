"""Round 4 REVE run for Track 03: continuous-time training data.

The exported windows of every training night are the 240 contiguous,
non-overlapping 5-s windows of the 20 minutes before the first N2 epoch, in
time order (boundary jumps between consecutive windows equal the in-window
sample step). Concatenating them recovers each night's continuous
preprocessed signal ending at N2 onset, which gives two things the fixed
windows hide:

- **Random-offset crops**: a 5-s window can end at any sample of the
  20 minutes, with the exact label ``(night_end - window_end) / fs``. Each
  epoch draws fresh windows (temporal-crop augmentation; the 18 windows per
  night in the two near-onset bins become a continuum).
- **Uncapped targets**: windows labelled 600 actually lie 600-1195 s before
  N2. Classes beyond 600 s (600-700, ..., 1100-1200) give the far windows a
  graded target; at decision time their mass is folded back to 600 s, where
  the metric caps the label.

The ordering is only used on TRAINING data; evaluation still scores every
val/test window on its own. Recipe otherwise as round 3's LoRA soup (r=16 on
QKVO + norms, SORD labels, augmentations, mixup, 5 seeds from one shared
initialisation, uniform soup, temperature from the TRAIN twin).
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

LORA = {"lora": True, "ft_epochs": 5}
PLAN = json.loads(os.environ.get("SLEEP_PLAN", "null") or "null") or [
    {"name": "crop_train", "trainval": False, "crop": True, "seeds": [0, 1, 2, 3, 4], **LORA},
    {"name": "crop_trainval", "trainval": True, "calib_from": "crop_train", "crop": True,
     "seeds": [0, 1, 2, 3, 4], **LORA},
    {"name": "cropunc_train", "trainval": False, "crop": True, "uncapped": True,
     "seeds": [0, 1, 2, 3, 4], **LORA},
    {"name": "cropunc_trainval", "trainval": True, "calib_from": "cropunc_train", "crop": True,
     "uncapped": True, "seeds": [0, 1, 2, 3, 4], **LORA},
    {"name": "cropunc8_train", "trainval": False, "crop": True, "uncapped": True,
     "seeds": [0, 1, 2, 3, 4], **{**LORA, "ft_epochs": 8}},
    {"name": "cropunc8_trainval", "trainval": True, "calib_from": "cropunc8_train", "crop": True,
     "uncapped": True, "seeds": [0, 1, 2, 3, 4], **{**LORA, "ft_epochs": 8}},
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
FS_IN = float(META["sfreq"])
WIN = int(META["n_times"])                       # 600 samples = 5 s
SFREQ = 200
N_REVE = int(round(WIN * SFREQ / FS_IN))         # 1000 samples at 200 Hz

BIN_EDGES = np.array([0.0, 40.0, 90.0, 300.0, 600.0])
SEVERITY = np.array([10.0, 5.0, 3.0, 1.0])
EDGES_CAP = np.array([0, 10, 20, 30, 40, 55, 70, 90, 120, 150, 200, 250,
                      300, 360, 420, 480, 540, 599.5, 601.0])
EDGES_UNC = np.array([0, 10, 20, 30, 40, 55, 70, 90, 120, 150, 200, 250,
                      300, 360, 420, 480, 540, 600, 700, 800, 900, 1000, 1100, 1201.0])


def bin_index(y):
    return np.clip(np.digitize(y, BIN_EDGES[1:-1]), 0, 3)


def bmae(y, p, w=None):
    idx, err = bin_index(y), np.abs(np.asarray(p) - y)
    maes = np.array([err[idx == b].mean() for b in range(4)])
    w = np.ones(4) if w is None else np.asarray(w, float)
    return float((maes * w).sum() / w.sum())


def decode(proba, values, binw):
    w = proba * binw[bin_index(values)][None, :]
    order = np.argsort(values, kind="stable")
    v, w = values[order], w[:, order]
    cw = np.cumsum(w, 1)
    return v[np.argmax(cw >= cw[:, -1:] / 2.0, axis=1)]


def load(split):
    d = np.load(DATA / f"{split}.npz")
    X, y = d["X"], d["y"].astype(np.float64)
    if SMOKE:                                    # two whole nights per split
        X, y = X[:480], y[:480]
    return X, y


def nights(X, y):
    """Split time-ordered windows into nights; return continuous signals and
    the uncapped time-to-N2 of every window (window end to night end)."""
    brk = np.r_[True, y[1:] > y[:-1]]
    starts = np.flatnonzero(brk)
    ends = np.r_[starts[1:], len(y)]
    sig, yu = [], np.empty(len(y))
    for a, b in zip(starts, ends):
        assert y[b - 1] == 0 and np.all(np.diff(y[a:b]) <= 0), "windows not time-ordered"
        sig.append(np.concatenate(list(X[a:b]), axis=-1))     # (C, n*WIN)
        yu[a:b] = (WIN / FS_IN) * np.arange(b - a)[::-1]
    assert np.allclose(np.minimum(yu, 600.0), y), "uncapped targets inconsistent"
    lens = {s.shape[-1] for s in sig}
    assert len(lens) == 1, f"nights differ in length {lens}"
    return np.stack(sig).astype(np.float32), yu


Xtr, ytr = load("train")
Xva, yva = load("val")
Xte, yte = load("test")
Str, yu_tr = nights(Xtr, ytr)
Sva, yu_va = nights(Xva, yva)
PRIOR = np.bincount(bin_index(ytr), minlength=4) / len(ytr)
W_BMAE, W_SEV = 1.0 / PRIOR, SEVERITY / PRIOR


def class_space(uncapped):
    """(edges, train values, decision values): decision values fold >=600 to 600."""
    edges = EDGES_UNC if uncapped else EDGES_CAP
    y = yu_tr if uncapped else ytr
    cls = np.clip(np.digitize(y, edges[1:-1]), 0, len(edges) - 2)
    values = np.array([np.median(y[cls == k]) if np.any(cls == k)
                       else (edges[k] + edges[k + 1]) / 2 for k in range(len(edges) - 1)])
    if not uncapped:
        values[-1] = 600.0
    return edges, values, np.minimum(values, 600.0)


def prep(X):
    """Resample windows to 200 Hz exactly as submission.py does."""
    x = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    x = F.interpolate(x, size=N_REVE, mode="linear", align_corners=False)
    return x.clamp(-20, 20)


xtr, xva, xte = prep(Xtr), prep(Xva), prep(Xte)
TRAIN = {}


def set_train(cfg):
    """Training pool: nights (for crops) or fixed windows, with uncapped labels."""
    tv = cfg.get("trainval", False)
    TRAIN.update(
        nights=torch.as_tensor(np.concatenate([Str, Sva]) if tv else Str, device=DEV),
        x=torch.cat([xtr, xva]) if tv else xtr,
        yu=torch.as_tensor(np.concatenate([yu_tr, yu_va]) if tv else yu_tr,
                           dtype=torch.float32, device=DEV),
        n=len(ytr) + (len(yva) if tv else 0))


def sample_crops(n):
    """Random 5-s windows from the continuous nights, with exact labels."""
    S = TRAIN["nights"]
    R, C, L = S.shape
    r = torch.randint(0, R, (n,), device=DEV)
    e = torch.randint(WIN, L + 1, (n,), device=DEV)          # end sample (exclusive)
    t = (e - WIN)[:, None] + torch.arange(WIN, device=DEV)[None, :]
    x = S[r[:, None, None], torch.arange(C, device=DEV)[None, :, None], t[:, None, :]]
    x = F.interpolate(x, size=N_REVE, mode="linear", align_corners=False).clamp(-20, 20)
    return x, (L - e).float() / FS_IN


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
    def __init__(self, n_classes, lora):
        super().__init__()
        self.backbone = M.REVE.from_pretrained(
            "brain-bzh/reve-base", n_outputs=n_classes, n_chans=len(CH_POS),
            n_times=N_REVE, sfreq=SFREQ, chs_info=None)
        self.backbone.default_pos = self.backbone.get_positions(CH_POS)
        if lora:
            for mod in list(self.backbone.transformer.modules()):
                for cname, child in list(mod.named_children()):
                    if cname in ("to_qkv", "to_out") and isinstance(child, nn.Linear):
                        setattr(mod, cname, LoRALinear(child))
        self.norm = nn.LayerNorm(512)
        # kept for checkpoint compatibility with submission.py (amp=False)
        self.register_buffer("amp_mu", torch.zeros(2))
        self.register_buffer("amp_sd", torch.ones(2))
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(512, n_classes))

    def forward(self, x):
        m = x.mean(-1, keepdim=True)
        s = x.std(-1, keepdim=True).clamp_min(1e-6)
        z = ((x - m) / s).clamp(-15, 15)
        f = self.backbone(z, return_features=True)
        f = f["features"] if isinstance(f, dict) else f
        return self.head(self.norm(f.reshape(f.shape[0], -1, f.shape[-1]).mean(1)))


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
    return float(t.exp().detach())


def param_groups(model, cfg):
    """LoRA adapters + norms (or everything) of the backbone, plus the head."""
    head = list(model.head.parameters()) + list(model.norm.parameters())
    lora = cfg.get("lora", False)
    groups = []
    for n, p in model.backbone.named_parameters():
        train = not n.startswith("final_layer") and (
            not lora or "lora_" in n or "norm" in n or n.startswith("ln"))
        p.requires_grad_(train)
        if train:
            groups.append(p)
    return [{"params": groups, "lr": cfg.get("lr", 5e-4 if lora else 5e-5)},
            {"params": head, "lr": cfg.get("lr_head", 1e-3)}]


class Space:
    """Class space of one group: SORD targets on the training side, decision
    values (folded to 600 s) on the evaluation side."""

    def __init__(self, uncapped, tau=20.0):
        self.uncapped = uncapped
        self.edges, self.values, self.dec_values = class_space(uncapped)
        self.v_t = torch.as_tensor(self.values, dtype=torch.float32, device=DEV)
        self.tau = tau
        self.K = len(self.values)

    def targets(self, y_unc):
        y = y_unc if self.uncapped else y_unc.clamp(max=600.0)
        d = -(y[:, None] - self.v_t[None, :]).abs() / self.tau
        return F.softmax(d, -1)

    def to_class(self, y):
        return np.clip(np.digitize(y, self.edges[1:-1]), 0, len(self.edges) - 2)

    def fold18(self, p):
        """Posterior over the 18 capped classes (all >=600 mass in the last)."""
        return np.concatenate([p[:, :17], p[:, 17:].sum(1, keepdims=True)], 1)


def train(model, cfg, space, n_ep, seed, log):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.AdamW(param_groups(model, cfg), weight_decay=cfg.get("wd", 0.05))
    bs = cfg.get("bs", 128)
    spe = int(np.ceil(TRAIN["n"] / bs))
    total, warm = n_ep * spe, spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) *
        0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    mix = cfg.get("mixup", 0.2)
    for ep in range(n_ep):
        model.train()
        t0, tot = time.time(), 0.0
        perm = torch.randperm(TRAIN["n"], device=DEV)
        for i in range(spe):
            if cfg.get("crop"):
                xb, yb = sample_crops(bs)
            else:
                idx = perm[i * bs:(i + 1) * bs]
                xb, yb = TRAIN["x"][idx], TRAIN["yu"][idx]
            qb = space.targets(yb)
            xb, _ = AUG(xb, torch.zeros(len(xb), device=DEV))
            if mix > 0:
                lam = float(np.random.beta(mix, mix))
                j = torch.randperm(len(xb), device=DEV)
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
            tot += loss.item() * len(xb)
        v = float("nan")
        if not cfg.get("trainval"):
            pv = F.softmax(logits_of(model, xva), -1).cpu().numpy()
            v = bmae(yva, decode(pv, space.dec_values, W_BMAE))
        log.append({"seed": seed, "epoch": ep, "loss": tot / (spe * bs), "val_bmae": v,
                    "sec": time.time() - t0})
        print(f"  [{cfg['name']} s{seed}] ep {ep} loss {tot/(spe*bs):.3f} val {v:6.1f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    return {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}


FITTED_T = {}


def evaluate_and_save(model, tag, cfg, space, extra, save_weights=True):
    lv, lt = logits_of(model, xva), logits_of(model, xte)
    if cfg.get("trainval"):
        T = FITTED_T.get(f"{cfg['calib_from']}_uniformsoup", 0.88)
    else:
        T = fit_temperature(lv, space.to_class(yu_va if space.uncapped else yva))
        FITTED_T[tag] = T
    pv = F.softmax(lv / T, -1).cpu().numpy()
    pt = F.softmax(lt / T, -1).cpu().numpy()
    res = {"tag": tag, "arch": "reve", "cfg": cfg, "temperature": T,
           "class_values": space.dec_values.tolist(),
           "val_bmae": bmae(yva, decode(pv, space.dec_values, W_BMAE)),
           "test_bmae": bmae(yte, decode(pt, space.dec_values, W_BMAE)),
           "test_wbmae": bmae(yte, decode(pt, space.dec_values, W_SEV), SEVERITY),
           "params_M": sum(p.numel() for p in model.parameters()) / 1e6, **extra}
    # 18-class posteriors (>=600 mass folded) so every round shares one format
    np.save(OUT / f"proba_{tag}_val.npy", space.fold18(pv).astype(np.float32))
    np.save(OUT / f"proba_{tag}_test.npy", space.fold18(pt).astype(np.float32))
    if save_weights:
        torch.save({k: (v.half() if v.is_floating_point() else v)
                    for k, v in model.state_dict().items()},
                   OUT / f"weights_{tag}.pt")
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(f"== {tag}: val {res['val_bmae']:.1f} | test bMAE {res['test_bmae']:.1f} "
          f"W-bMAE {res['test_wbmae']:.1f} | T={T:.2f}", flush=True)
    return res


def soup(model, states):
    avg = {k: (sum(s[k].float() for s in states) / len(states)
               if states[0][k].is_floating_point() else states[0][k]) for k in states[0]}
    model.load_state_dict(avg)
    return model


def run_group(cfg):
    name = cfg["name"]
    ft_ep = 1 if SMOKE else cfg.get("ft_epochs", 5)
    space = Space(cfg.get("uncapped", False))
    set_train(cfg)
    log = []
    torch.manual_seed(1000)                      # shared init -> soup-compatible
    model = REVESleep(space.K, cfg.get("lora", False)).to(DEV)
    init_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    states = []
    for seed in cfg["seeds"]:
        model.load_state_dict(init_state)
        state = train(model, cfg, space, ft_ep, seed, log)
        model.load_state_dict(state)
        evaluate_and_save(model, f"{name}_s{seed}", cfg, space, {"seed": seed},
                          save_weights=False)
        states.append(state)
    soup(model, states)
    evaluate_and_save(model, f"{name}_uniformsoup", cfg, space, {"members": cfg["seeds"]})
    with open(OUT / f"log_{name}.json", "w") as f:
        json.dump(log, f)
    del model
    if DEV == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    print("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "",
          "| train nights", Str.shape, "val nights", Sva.shape, flush=True)
    np.save(OUT / "class_values.npy", class_space(False)[2])
    for cfg in PLAN:
        try:
            run_group(cfg)
        except Exception as e:
            import traceback
            traceback.print_exc()
            with open(OUT / "results.jsonl", "a") as f:
                f.write(json.dumps({"tag": cfg["name"], "error": repr(e)}) + "\n")
    print("ALL DONE", flush=True)
