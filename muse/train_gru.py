"""Causal GRU over per-window features for the streamed Muse task.

Each recording is a sequence of 5-s windows from its start. At every step the
model sees only the current and past windows (a forward GRU) plus elapsed
time, and outputs a posterior over uncapped remaining time (``mlib.EDGES``),
decoded with the per-recording W-bMAE Bayes rule (``mlib.decode``).

    python muse/train_gru.py --seeds 0 1 2 3 4 --out <dir> [--trainval]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import K, class_of, class_values, decode, features, load, score, structure  # noqa: E402

N_SIG, N_PER = 6, 35          # features.SIGNALS x features.N_PER_SIG


PHASE = os.environ.get("SLEEP_PHASE") == "1"
N_TIME = 8 if PHASE else 2


class SleepGRU(nn.Module):
    def __init__(self, d_in, hidden=96, emb=64, drop=0.25, layers=1, n_out=K):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(drop), nn.Linear(d_in, emb), nn.GELU(),
                                 nn.LayerNorm(emb))
        self.gru = nn.GRU(emb + N_TIME, hidden, num_layers=layers, batch_first=True,
                          dropout=drop if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden + emb + N_TIME, n_out))

    @staticmethod
    def time_feats(k):
        """Elapsed time; with PHASE also the window's position in its 30-s
        scoring epoch counted from the recording start ((k + 1) mod 6)."""
        kf = k.float()
        t = [kf / 100.0, torch.log1p(kf) / 5.0]
        out = torch.stack(t, -1)
        if PHASE:
            out = torch.cat([out, F.one_hot((k + 1) % 6, 6).float()], -1)
        return out

    def forward(self, x, k, h=None):
        """x (B, L, D) standardized features, k (B, L) window index."""
        e = torch.cat([self.inp(x), self.time_feats(k)], -1)
        o, h = self.gru(e, h)
        return self.head(torch.cat([o, e], -1)), h


class SleepTF(nn.Module):
    """Causal transformer over the window sequence (each step attends to the
    past windows of its recording only). Same interface as SleepGRU; ``h`` is
    unused (streaming re-runs the prefix)."""

    def __init__(self, d_in, hidden=96, emb=96, drop=0.25, layers=2, n_out=K, heads=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(drop), nn.Linear(d_in, emb), nn.GELU(),
                                 nn.LayerNorm(emb))
        self.proj = nn.Linear(emb + N_TIME, hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, drop, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden + emb + N_TIME, n_out))

    def forward(self, x, k, h=None):
        e = torch.cat([self.inp(x), SleepGRU.time_feats(k)], -1)
        L = x.shape[1]
        mask = torch.triu(torch.full((L, L), float("-inf"), device=x.device), 1)
        o = self.enc(self.proj(e), mask=mask, is_causal=True)
        return self.head(torch.cat([o, e], -1)), None


# ------------------------------------------------ lattice-mixture output head
M_LAT = 61                 # epochs ahead (lattice points) covered by the aligned component


def cont_spread():
    """(K, N_CELLS): coarse class -> uniform mass over its 5-s cells."""
    from mlib import CELL_VALUES, N_CELLS, class_of as _c
    S = np.zeros((K, N_CELLS), np.float32)
    S[_c(CELL_VALUES + 2.5), np.arange(N_CELLS)] = 1.0
    return torch.as_tensor(S / np.maximum(S.sum(1, keepdims=True), 1))


def lattice_cells(k):
    """(.., M_LAT) cell index of each lattice point at window index k: N2 on the
    30-s grid from the recording start means remaining = 30 m - 5 (k + 1)."""
    from mlib import N_CELLS
    c0 = (-(k + 1)) % 6                                     # first lattice cell
    c = c0[..., None] + 6 * torch.arange(M_LAT, device=k.device)
    return c.clamp(max=N_CELLS - 1), c < N_CELLS


def lattice_parts(logits, k, spread):
    """Lattice (on-grid) and continuous (off-grid) components over cells."""
    from mlib import N_CELLS
    lat = F.softmax(logits[..., 1:1 + M_LAT], -1)
    cont = F.softmax(logits[..., 1 + M_LAT:], -1) @ spread
    cells, ok = lattice_cells(k)
    lat = lat * ok
    P = torch.zeros(*lat.shape[:-1], N_CELLS, device=lat.device)
    P = P.scatter_add(-1, cells, lat)
    return P / P.sum(-1, keepdim=True).clamp_min(1e-12), cont


def lattice_proba(logits, k, spread):
    """Head output (.., 1 + M_LAT + K) -> probability over the 5-s cells."""
    from mlib import N_CELLS
    pi = torch.sigmoid(logits[..., 0:1])
    lat = F.softmax(logits[..., 1:1 + M_LAT], -1)
    cont = F.softmax(logits[..., 1 + M_LAT:], -1) @ spread           # (.., N_CELLS)
    cells, ok = lattice_cells(k)
    lat = lat * ok
    P = torch.zeros(*lat.shape[:-1], N_CELLS, device=lat.device)
    P = P.scatter_add(-1, cells, lat)
    P = P / P.sum(-1, keepdim=True).clamp_min(1e-12)
    return pi * P + (1 - pi) * cont


class SleepTCN(nn.Module):
    """Causal temporal CNN over the window sequence: dilated causal 1-D
    convolutions (receptive field ~63 windows = 5 min), residual blocks."""

    def __init__(self, d_in, hidden=96, emb=96, drop=0.25, layers=6, n_out=K):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(drop), nn.Linear(d_in, emb), nn.GELU(),
                                 nn.LayerNorm(emb))
        self.proj = nn.Linear(emb + N_TIME, hidden)
        self.convs = nn.ModuleList([nn.Conv1d(hidden, hidden, 3, dilation=2 ** i) for i in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden + emb + N_TIME, n_out))

    def forward(self, x, k, h=None):
        e = torch.cat([self.inp(x), SleepGRU.time_feats(k)], -1)
        z = self.proj(e).transpose(1, 2)                       # (B, H, L)
        for conv, norm in zip(self.convs, self.norms):
            pad = conv.dilation[0] * 2                         # left padding only: causal
            y = conv(F.pad(z, (pad, 0)))
            z = z + self.drop(F.gelu(norm(y.transpose(1, 2)).transpose(1, 2)))
        return self.head(torch.cat([z.transpose(1, 2), e], -1)), None


def sequences(split, mu, sd):
    d = load(split)
    rec, k, N, r = structure(d)
    Fz = (features(split) - mu) / sd
    seqs = []
    for i in np.unique(rec):
        idx = np.flatnonzero(rec == i)
        seqs.append((Fz[idx].astype(np.float32), k[idx], class_of(r[idx]), idx))
    return d, (rec, k, N, r), seqs


def batchify(seqs, ids):
    L = max(len(seqs[i][0]) for i in ids)
    D = seqs[ids[0]][0].shape[1]
    x = np.zeros((len(ids), L, D), np.float32)
    k = np.zeros((len(ids), L), np.int64)
    c = np.full((len(ids), L), -100, np.int64)
    w = np.zeros((len(ids), L), np.float32)
    rr = np.zeros((len(ids), L), np.float32)
    for j, i in enumerate(ids):
        n = len(seqs[i][0])
        x[j, :n], k[j, :n], c[j, :n] = seqs[i][0], seqs[i][1], seqs[i][2]
        w[j, :n] = seqs[i][4] if len(seqs[i]) > 4 else 1.0
        rr[j, :n] = seqs[i][5] if len(seqs[i]) > 5 else 0.0
    return (torch.from_numpy(x), torch.from_numpy(k), torch.from_numpy(c), torch.from_numpy(w),
            torch.from_numpy(rr))


CH_MASK = None          # (4, d) bool from features.channel_masks, set by the caller
N_STACK = 0             # stacked log-prob columns at the end of the feature layout, set by the caller
AUX_THR = (40.0, 90.0, 300.0, 600.0)   # boundary heads (cfg "aux_bins": loss weight): the W-bMAE bin edges


def mirror_perm(d):
    """Column permutation that swaps left and right (TP9<->TP10, AF7<->AF8) in the
    v1 feature block (6 signals x 35, all sign-invariant); other columns stay."""
    from features import N_PER_SIG
    perm = np.arange(d)
    for s_, t_ in enumerate((3, 2, 1, 0, 4, 5)):
        perm[s_ * N_PER_SIG:(s_ + 1) * N_PER_SIG] = np.arange(t_ * N_PER_SIG, (t_ + 1) * N_PER_SIG)
    return torch.as_tensor(perm)


def augment(x, gen, noise=0.1, p_drop=0.15, p_stack=0.0, p_feat=0.0, p_mirror=0.0,
            p_mid=0.0, stack_on_loss=False, lens=None):
    """Feature noise + simulated loss of one Muse channel: every feature that
    depends on it is set to its training mean (0 after standardisation).
    p_stack: share of sequences whose stacked log-prob inputs are hidden (set to 0);
    p_feat: share whose hand-made features are hidden instead (never both);
    p_mirror: share whose hand-made features are mirrored left/right;
    p_mid: share of channel losses that start at a uniformly random window of the
    recording (``lens``: true lengths) instead of its first;
    stack_on_loss: also hide the stacked inputs over the lost span (the stacked
    encoder sees all channels, so its output is unreliable once one is dead)."""
    x = x + noise * torch.randn(x.shape, generator=gen)
    B = x.shape[0]
    if p_mirror > 0:
        d = CH_MASK.shape[1]
        perm = torch.cat([r * d + mirror_perm(d) for r in range(x.shape[-1] // d)])
        for b in torch.nonzero(torch.rand(B, generator=gen) < p_mirror).flatten().tolist():
            x[b] = x[b][:, perm]
    if p_stack > 0 and N_STACK:
        d = CH_MASK.shape[1]
        cols = torch.cat([torch.arange(r * d + d - N_STACK, (r + 1) * d) for r in range(x.shape[-1] // d)])
        u = torch.rand(B, generator=gen)
        for b in torch.nonzero(u < p_stack).flatten().tolist():
            x[b, :, cols] = 0.0
        if p_feat > 0:
            keep = torch.zeros(x.shape[-1], dtype=torch.bool)
            keep[cols] = True
            for b in torch.nonzero((u >= p_stack) & (u < p_stack + p_feat)).flatten().tolist():
                x[b, :, ~keep] = 0.0
    drop = torch.rand(B, generator=gen) < p_drop
    if drop.any():
        mask = torch.as_tensor(CH_MASK)
        reps = x.shape[-1] // mask.shape[1]           # deviation inputs repeat the layout
        mask = mask.repeat(1, reps)
        ch = torch.randint(0, 4, (B,), generator=gen)
        if p_mid > 0:                                  # no extra draws otherwise: old configs reproduce
            mid = torch.rand(B, generator=gen) < p_mid
            frac = torch.rand(B, generator=gen)
        else:
            mid = torch.zeros(B, dtype=torch.bool)
            frac = torch.zeros(B)
        x = x.clone()
        if stack_on_loss and N_STACK:
            d = CH_MASK.shape[1]
            scols = torch.cat([torch.arange(r * d + d - N_STACK, (r + 1) * d) for r in range(reps)])
        for b in torch.nonzero(drop).flatten().tolist():
            j0 = int(frac[b] * int(lens[b])) if (mid[b] and lens is not None) else 0
            x[b, j0:, mask[int(ch[b])]] = 0.0
            if stack_on_loss and N_STACK:
                x[b, j0:, scols] = 0.0
    return x


@torch.no_grad()
def posterior(model, seqs, n_total, lattice=False, p_grid=None):
    """p_grid: per-sequence P(on-grid) -> gated mixture (gated head)."""
    model.eval()
    from mlib import N_CELLS
    P = np.zeros((n_total, N_CELLS if lattice else K), np.float32)
    spread = cont_spread() if lattice else None
    for j, s in enumerate(seqs):
        kk = torch.from_numpy(s[1])[None]
        logits, _ = model(torch.from_numpy(s[0])[None], kk)
        if getattr(model, "n_aux", 0):
            logits = logits[..., :-model.n_aux]
        if p_grid is not None:
            Pl, Pc = lattice_parts(logits, kk, spread)
            P[s[3]] = (p_grid[j] * Pl + (1 - p_grid[j]) * Pc)[0].numpy()
            continue
        if lattice:
            P[s[3]] = lattice_proba(logits, kk, spread)[0].numpy()
            continue
        p = F.softmax(logits[0], -1).numpy()[:, :K]      # drop an "already in N2" class
        P[s[3]] = p / p.sum(1, keepdims=True)
    return P


@torch.no_grad()
def aux_posterior(model, seqs, n_total):
    """(n, len(AUX_THR)) P(remaining < thr) from the boundary heads (``aux_bins`` configs)."""
    model.eval()
    A = np.zeros((n_total, model.n_aux), np.float32)
    for s in seqs:
        logits, _ = model(torch.from_numpy(s[0])[None], torch.from_numpy(s[1])[None])
        A[s[3]] = torch.sigmoid(logits[0, :, -model.n_aux:]).numpy()
    return A


def soft_targets(c, smooth):
    """Ordinal label smoothing: mass on neighbouring classes decays geometrically."""
    valid = c >= 0
    cc = c.clamp(min=0)
    j = torch.arange(K)
    q = smooth ** (j[None, None, :] - cc[..., None]).abs().float()
    q = q / q.sum(-1, keepdim=True)
    return q, valid


def train_one(seed, tr_seqs, va, epochs, values, log, cfg=None, init=None):
    """``init``: a state dict to start from (pretrained weights), else a fresh model."""
    cfg = cfg or {}
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    n_out = K + (1 if cfg.get("post") == "extra" else 0)
    if cfg.get("head") in ("lattice", "gated"):
        n_out = 1 + M_LAT + K
        spread = cont_spread()
    thr = tuple(cfg.get("aux_thr", AUX_THR))
    n_aux = len(thr) if cfg.get("aux_bins") else 0          # extra "remaining < thr" logits
    arch = {"tf": SleepTF, "tcn": SleepTCN}.get(cfg.get("arch"), SleepGRU)
    model = arch(tr_seqs[0][0].shape[1], cfg.get("hidden", 96), cfg.get("emb", 64),
                 cfg.get("drop", 0.25), cfg.get("layers", {SleepTF: 2, SleepTCN: 6}.get(arch, 1)), n_out + n_aux)
    model.n_aux = n_aux
    if init is not None:                       # pretrained encoder; tensors that differ in shape
        own = model.state_dict()               # (the head when the pretraining heads differ) stay fresh
        model.load_state_dict({k_: v for k_, v in init.items()
                               if k_ in own and v.shape == own[k_].shape
                               and not (cfg.get("reinit_head") and k_.startswith("head."))}, strict=False)
    lr = cfg.get("lr", 2e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.get("wd", 1e-2))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(tr_seqs) / 16)))
    best = (np.inf, None, -1)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tr_seqs), generator=gen).tolist()
        for i in range(0, len(perm), 16):
            x, k, c, wt, rr = batchify(tr_seqs, perm[i:i + 16])
            if cfg.get("k_shift"):             # pretraining: decouple elapsed time from the target
                k = k + torch.randint(0, int(cfg["k_shift"]) + 1, (len(k), 1), generator=gen)
            logits, _ = model(augment(x, gen, cfg.get("noise", 0.1), cfg.get("p_drop", 0.15),
                                      cfg.get("stack_drop", 0.0), cfg.get("feat_drop", 0.0),
                                      cfg.get("mirror", 0.0), cfg.get("p_mid", 0.0),
                                      bool(cfg.get("stack_on_loss", False)), (c >= 0).sum(1)), k)
            if n_aux:
                aux, logits = logits[..., -n_aux:], logits[..., :-n_aux]
            if cfg.get("aux_only"):            # pretraining on the boundary heads alone
                loss = torch.zeros(())
            elif cfg.get("smooth", 0.0) > 0:
                q, valid = soft_targets(c, cfg["smooth"])
                ll = -(q * F.log_softmax(logits, -1)).sum(-1)
                loss = ll[valid].mean()
            elif cfg.get("head") == "gated":
                # lattice expert on on-grid recordings, continuous expert on all;
                # inference mixes them with P(on-grid) from the recording start
                Pl, Pc = lattice_parts(logits, k, spread)
                cell = (rr.clamp(min=0) / 5.0).floor().long().clamp(max=Pl.shape[-1] - 1)
                valid = c >= 0
                n_valid = valid.sum(1).clamp(min=1)
                last_r = rr.gather(1, (n_valid - 1)[:, None])[:, 0]
                on_grid = (last_r.abs() < 1e-3)[:, None] & valid
                ll_c = torch.log(Pc.gather(-1, cell[..., None])[..., 0].clamp_min(1e-9))
                ll_l = torch.log(Pl.gather(-1, cell[..., None])[..., 0].clamp_min(1e-9))
                loss = -(ll_c[valid].sum() + ll_l[on_grid].sum()) / valid.sum()
            elif cfg.get("head") == "lattice":
                # exact mixture likelihood of the true 5-s cell
                P = lattice_proba(logits, k, spread)
                cell = (rr.clamp(min=0) / 5.0).floor().long().clamp(max=P.shape[-1] - 1)
                ll = torch.log(P.gather(-1, cell[..., None])[..., 0].clamp_min(1e-9))
                valid = c >= 0
                loss = -ll[valid].mean()
            elif cfg.get("alpha", 0.0) > 0:
                # metric-weighted likelihood: each step weighted by its
                # per-recording W-bMAE weight ** alpha (decode with 1 - alpha)
                ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), c.reshape(-1),
                                     ignore_index=-100, reduction="none")
                ww = wt.reshape(-1) ** cfg["alpha"] * (c.reshape(-1) >= 0)
                loss = (ce * ww).sum() / ww.sum()
            else:
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), c.reshape(-1),
                                       ignore_index=-100)
            if n_aux:                  # boundary heads: BCE on "remaining < 40 / 90 / 300 / 600 s"
                valid = c >= 0
                tgt = (rr[..., None] < torch.as_tensor(thr)).float()
                bce = F.binary_cross_entropy_with_logits(aux, tgt, reduction="none").mean(-1)
                loss = loss + float(cfg["aux_bins"]) * bce[valid].mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if va is not None and (ep % 5 == 4 or ep == epochs - 1):
            d, (rec, k, N, r), seqs = va
            P = posterior(model, seqs, len(d["y"]))
            w = score(d["y"].astype(float), decode(P, k, values), rec)[0]
            log.append({"seed": seed, "epoch": ep, "val_wbmae": w})
            print(f"  s{seed} ep {ep} loss {loss.item():.3f} val W-bMAE {w:.2f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--trainval", action="store_true")
    ap.add_argument("--cfg", default="{}", help='e.g. {"hidden": 128, "emb": 96}')
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    cfg = json.loads(args.cfg)
    global CH_MASK
    from features import channel_masks
    Ftr = features("train")
    CH_MASK = channel_masks(Ftr.shape[1])
    if args.trainval:
        Ftr = np.concatenate([Ftr, features("val")])
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    _, (_, _, _, r_tr), tr_seqs = sequences("train", mu, sd)
    values = class_values(r_tr)
    va = sequences("val", mu, sd)
    te = sequences("test", mu, sd)
    if args.trainval:
        tr_seqs = tr_seqs + va[2]
    log, Pv, Pt = [], 0, 0
    for seed in args.seeds:
        t = time.time()
        m = train_one(seed, tr_seqs, None if args.trainval else va, args.epochs, values, log, cfg)
        torch.save(m.state_dict(), args.out / f"gru_s{seed}.pt")
        Pv = Pv + posterior(m, va[2], len(va[0]["y"]))
        Pt = Pt + posterior(m, te[2], len(te[0]["y"]))
        print(f"seed {seed} done ({time.time()-t:.0f}s)", flush=True)
    Pv, Pt = Pv / len(args.seeds), Pt / len(args.seeds)
    np.save(args.out / "proba_val.npy", Pv)
    np.save(args.out / "proba_test.npy", Pt)
    res = {}
    for name, (d, (rec, k, N, r), _), P in (("val", va, Pv), ("test", te, Pt)):
        w, b, _ = score(d["y"].astype(float), decode(P, k, values), rec)
        res[name] = w
        print(f"{len(args.seeds)}-seed ensemble {name}: W-bMAE {w:.2f}  bMAE {b:.1f}", flush=True)
    np.savez(args.out / "norm.npz", mu=mu, sd=sd, values=values,
             hidden=cfg.get("hidden", 96), emb=cfg.get("emb", 64))
    (args.out / "result.json").write_text(json.dumps({"args": vars(args) | {"out": str(args.out)},
                                                      "scores": res, "log": log}))


if __name__ == "__main__":
    main()
