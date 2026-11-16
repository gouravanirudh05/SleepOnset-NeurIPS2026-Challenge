"""Track 03 (Sleep Onset), Muse streamed task - REVE-stacked causal GRU ensemble.

Evaluation streams each recording one 5-s window at a time (B = 1), forward
in time, on a fresh copy of the model whose ``reset_state()`` runs first.
Per recording the model keeps the window count, every GRU's hidden state and
running feature sums, and P(trimmed start) from the first window.

1. per-window features from raw microvolts (band power, ratios, spectral
   shape, Hjorth, EMG; TP9/AF7/AF8/TP10 plus AF7-AF8 and TP9-TP10);
2. REVE-base (El Ouahidi et al., NeurIPS 2025; LoRA merged, re-implemented
   in plain PyTorch) gives per-window log-probabilities over 21 latency
   classes, stacked as extra inputs for some groups;
3. groups of causal GRUs (several seeds each) over the standardized inputs
   plus elapsed time and the window's phase in its 30-s scoring epoch
   (first-N2 annotations sit on a 30-s grid from the recording start).
   Class heads give latency-class posteriors; lattice heads mix "N2 at the
   m-th epoch boundary ahead" with an off-grid component. All map onto 5-s
   cells of remaining time and are averaged;
4. if the first window shows no device-start transient (a trimmed
   recording; those all start 15-25 min before N2), the posterior
   restricted to such lengths is mixed in with weight P(trimmed);
5. Bayes decision for the per-recording W-bMAE (weighted median).

Only the current and past windows are used. Artifact: ``muse_v4.pt``.
Imports: numpy, torch.
"""

import copy
import json
import math
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from benchmark_utils.base_solver import CompetSolver

MUSE_CHANNELS = ["TP9", "AF7", "AF8", "TP10"]
SEV = np.array([10.0, 5.0, 3.0, 1.0])
BIN_EDGES = np.array([0.0, 40.0, 90.0, 300.0, 600.0])
WIN_S = 5.0
N_MIN, N_MAX = 12, 360       # recording lengths (windows) a posterior may imply
DEAD_UV = 0.1                # channel std below this (uV) in a window = dead
N_CELLS = 360                # 5-s cells of remaining time, 0-1800 s
CELL_VALUES = 5.0 * np.arange(N_CELLS)
M_LAT = 61                   # lattice points (epoch boundaries ahead)

# ------------------------------------------------------------ features
# <<FEATURES>>



# ------------------------------------------------------------ REVE encoder
class GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return F.gelu(gates) * x


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x)
        return out * self.weight


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, hidden_dim * 2, bias=False),
            GEGLU(),
            nn.Linear(hidden_dim, dim, bias=False),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, head_dim=64):
        super().__init__()
        self.heads = heads
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, head_dim * heads * 3, bias=False)
        self.to_out = nn.Linear(head_dim * heads, dim, bias=False)

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.to_qkv(self.norm(x)).chunk(3, dim=-1)
        q, k, v = (t.reshape(b, n, self.heads, -1).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


class TransformerBackbone(nn.Module):
    def __init__(self, dim, depth, heads, head_dim, mlp_dim):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([Attention(dim, heads, head_dim), FeedForward(dim, mlp_dim)])
            for _ in range(depth)
        ])

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


def fourier_emb_4d(positions_, dimension, freqs, increment_time=0.1, margin=0.4):
    positions = positions_.clone()
    positions[:, :, -1] *= increment_time
    batch_dims = list(positions.shape[:-1])
    freqs_w = torch.arange(freqs).to(positions)
    freqs_z = freqs_w[:, None]
    freqs_y = freqs_z[:, None]
    freqs_x = freqs_y[:, None]
    width = 1 + 2 * margin
    positions = positions + margin
    p_x = 2 * math.pi * freqs_x / width
    p_y = 2 * math.pi * freqs_y / width
    p_z = 2 * math.pi * freqs_z / width
    p_w = 2 * math.pi * freqs_w / width
    positions = positions[..., None, None, None, None, :]
    loc = (positions[..., 0] * p_x + positions[..., 1] * p_y
           + positions[..., 2] * p_z + positions[..., 3] * p_w)
    loc = loc.view(batch_dims + [-1])[..., :dimension // 2]
    return torch.cat([torch.cos(loc), torch.sin(loc)], dim=-1)


def add_time_patch(pos, num_patches):
    batch, nchans, _ = pos.shape
    rep = pos.unsqueeze(2).repeat(1, 1, num_patches, 1)
    t = torch.arange(0, num_patches, 1, device=pos.device).float()
    t = t.view(1, 1, num_patches, 1).expand(batch, nchans, num_patches, 1)
    return torch.cat((rep, t), dim=-1).view(batch, nchans * num_patches, 4)


class REVEEncoder(nn.Module):
    """REVE-base encoder: (B, C, T@200Hz) -> features (B, C, P, 512)."""

    def __init__(self, embed_dim=512, depth=22, heads=8, head_dim=64,
                 mlp_dim_ratio=2.66, freqs=4, patch_size=200, patch_overlap=20):
        super().__init__()
        self.embed_dim, self.freqs = embed_dim, freqs
        self.patch_size, self.patch_overlap = patch_size, patch_overlap
        self.to_patch_embedding = nn.Sequential(nn.Linear(patch_size, embed_dim))
        self.mlp4d = nn.Sequential(nn.Linear(4, embed_dim, bias=False), nn.GELU(),
                                   nn.LayerNorm(embed_dim))
        self.ln = nn.LayerNorm(embed_dim)
        self.transformer = TransformerBackbone(embed_dim, depth, heads, head_dim,
                                               int(embed_dim * mlp_dim_ratio))
        self.register_buffer("default_pos", torch.zeros(0, 3), persistent=False)

    def set_positions(self, ch_names, bank_path):
        bank = json.loads(open(bank_path).read())
        lower = {k.lower(): k for k in bank}
        names = [str(n).removeprefix("EEG ").split("-", 1)[0].strip() for n in ch_names]
        names = [n if n in bank else lower.get(n.lower(), n) for n in names]
        missing = [n for n in names if n not in bank]
        if missing:
            # A wrong position degrades one channel; a crash scores nothing.
            warnings.warn(f"REVE position bank has no entry for {missing}; using Cz")
        self.default_pos = torch.tensor([bank.get(n, bank["Cz"]) for n in names],
                                        dtype=torch.float32)

    def forward(self, eeg):
        patches = eeg.unfold(2, self.patch_size, self.patch_size - self.patch_overlap)
        b, c, p, _ = patches.shape
        pos = self.default_pos.to(eeg.device).expand(b, -1, -1)
        pos = add_time_patch(pos, p)
        pos_embed = self.ln(fourier_emb_4d(pos, self.embed_dim, self.freqs)
                            + self.mlp4d(pos))
        x = self.to_patch_embedding(patches).reshape(b, c * p, self.embed_dim) + pos_embed
        x = self.transformer(x)
        return x.reshape(b, c, p, self.embed_dim)


class REVEWin(nn.Module):
    """REVE window classifier: z-scored 200-Hz window + channel log amplitude."""

    def __init__(self, n_classes=21):
        super().__init__()
        self.backbone = REVEEncoder()
        self.norm = nn.LayerNorm(512)
        self.amp = nn.Sequential(nn.Linear(4, 32), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(512 + 32, n_classes))

    def forward(self, x):
        x = F.interpolate(x.float(), size=1000, mode="linear", align_corners=False)
        m, s = x.mean(-1, keepdim=True), x.std(-1, keepdim=True).clamp_min(1e-3)
        z = ((x - m) / s).clamp(-15, 15)
        f = self.backbone(z)
        h = self.norm(f.reshape(f.shape[0], -1, f.shape[-1]).mean(1))
        la = torch.log(s.squeeze(-1))
        return F.log_softmax(self.head(torch.cat([h, self.amp((la - 2.0) / 1.5)], -1)), -1)


# --------------------------------------------------------------- GRU
PHASE = False                # set from the checkpoint: 30-s epoch phase inputs


def time_feats(k):
    """Elapsed time; with PHASE also (k + 1) mod 6, the window's position in
    its 30-s scoring epoch counted from the recording start."""
    kf = k.float()
    out = torch.stack([kf / 100.0, torch.log1p(kf) / 5.0], -1)
    if PHASE:
        out = torch.cat([out, F.one_hot((k + 1) % 6, 6).float()], -1)
    return out


def n_time():
    return 8 if PHASE else 2


class SleepGRU(nn.Module):
    def __init__(self, d_in, hidden=96, emb=64, drop=0.25, layers=1, n_out=21):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(drop), nn.Linear(d_in, emb), nn.GELU(),
                                 nn.LayerNorm(emb))
        self.gru = nn.GRU(emb + n_time(), hidden, num_layers=layers, batch_first=True,
                          dropout=drop if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden + emb + n_time(), n_out))

    def forward(self, x, k, h=None):
        e = torch.cat([self.inp(x), time_feats(k)], -1)
        o, h = self.gru(e, h)
        return self.head(torch.cat([o, e], -1)), h


def spread_matrix(edges):
    """(K, N_CELLS): class -> uniform mass over its 5-s cells."""
    K = len(edges) - 1
    cls = np.clip(np.digitize(CELL_VALUES + 2.5, edges[1:-1]), 0, K - 1)
    S = np.zeros((K, N_CELLS))
    S[cls, np.arange(N_CELLS)] = 1.0
    return S / np.maximum(S.sum(1, keepdims=True), 1)


def lattice_cells(k):
    c = (-(k + 1)) % 6 + 6 * np.arange(M_LAT)
    return np.minimum(c, N_CELLS - 1), c < N_CELLS


def lattice_proba(logits, k, S_cont, p_grid=None):
    """Lattice-head logits (1 + M_LAT + K) at window k -> probability over cells.
    p_grid (gated head): P(on-grid) from the recording start replaces the
    learned mixing weight."""
    z = logits.astype(np.float64)
    pi = 1.0 / (1.0 + np.exp(-z[0])) if p_grid is None else p_grid
    lat = np.exp(z[1:1 + M_LAT] - z[1:1 + M_LAT].max())
    lat /= lat.sum()
    cont = np.exp(z[1 + M_LAT:] - z[1 + M_LAT:].max())
    cont /= cont.sum()
    cells, ok = lattice_cells(k)
    P = np.zeros(N_CELLS)
    np.add.at(P, cells, lat * ok)
    P /= max(P.sum(), 1e-12)
    return pi * P + (1 - pi) * (cont @ S_cont)


def trim_gate(proba, k, q_trim, lo, hi, nratio=None):
    """Recordings whose start was trimmed (no device-start transient in the
    first window) all have 15-25 min before N2: mix in the posterior restricted
    to those lengths, weighted by P(trimmed). nratio[N - 1] (optional) reweights
    by the trimmed-recording length prior over the training prior."""
    if q_trim <= 0:
        return proba
    Ntot = k + 1 + np.round(CELL_VALUES / WIN_S)
    ok = (Ntot >= lo) & (Ntot <= hi)
    r = proba * ok
    if nratio is not None:
        r = r * nratio[np.clip(Ntot.astype(int), 1, len(nratio)) - 1]
    if r.sum() <= 0:
        return proba
    return (1 - q_trim) * proba + q_trim * r / r.sum() * proba.sum()


def decode(proba, k, values):
    """Weighted median for the per-recording W-bMAE at window index k."""
    vc = np.minimum(values, 600.0)
    b = np.clip(np.digitize(vc, BIN_EDGES[1:-1]), 0, 3)
    Ntot = k + 1 + np.round(values / WIN_S)
    ok = (Ntot >= N_MIN) & (Ntot <= N_MAX)
    if np.any(proba * ok > 0):
        proba = proba * ok
    cnt = np.stack([np.minimum(Ntot, 8), np.clip(Ntot - 8, 0, 10),
                    np.clip(Ntot - 18, 0, 42), np.maximum(Ntot - 60, 0)], -1)
    Z = (SEV[None, :] * (cnt > 0)).sum(-1)
    nb = cnt[np.arange(len(values)), b]
    w = proba * SEV[b] / np.maximum(nb, 1) / Z
    order = np.argsort(vc, kind="stable")
    cw = np.cumsum(w[order])
    return float(vc[order][np.argmax(cw >= cw[-1] / 2)])



class StreamModel:
    """Stateful per-recording predictor (deepcopy-safe; networks are shared)."""

    def __init__(self, groups, reve, sfreq, order, device, trim=None):
        self.groups, self.reve, self.trim = groups, reve, trim
        self.sfreq, self.order, self.device = sfreq, order, device
        self.masks = channel_masks(N_PER_SIG * len(SIGNALS))
        self.reset_state()

    def reset_state(self):
        self.k = 0
        self.q_trim = 0.0
        self.sums = [np.zeros(len(g["mu"])) for g in self.groups]
        self.h = [[None] * len(g["nets"]) for g in self.groups]

    def __deepcopy__(self, memo):
        new = copy.copy(self)
        new.sums = [s.copy() for s in self.sums]
        new.h = [[None if h is None else h.clone() for h in hs] for hs in self.h]
        return new

    def _gate(self, x):
        """P(trimmed start) of this recording from its first window (raw uV)."""
        if self.trim is None:
            return
        t = self.trim
        v2 = "v2" in t                                 # detector v2: device-start rule + 32 features
        st = (start_features_v2 if v2 else start_features)(x, self.sfreq)
        dead = (np.isnan(x).mean(-1) > 0.5) | (np.nan_to_num(x).std(-1) < DEAD_UV)
        if v2 and device_start(x, dead):               # fresh device start: not trimmed
            self.q_trim = 0.0
            return
        for c in np.flatnonzero(dead):                 # dead channel: neutral (training mean)
            cols = np.arange(c, len(st), 4)
            st[cols] = t["mu"][cols]
        z = ((st - t["mu"]) / t["sd"]) @ t["coef"] + t["intercept"][0]
        self.q_trim = float(1.0 - 1.0 / (1.0 + np.exp(-z)))

    @torch.inference_mode()
    def predict(self, X):
        Xn = np.asarray(X.detach().cpu().numpy() if torch.is_tensor(X) else X, np.float64)
        Xn = Xn[:, self.order]                                   # TP9, AF7, AF8, TP10
        if self.k == 0:
            self._gate(Xn[0])
        dead = (np.isnan(Xn).mean(-1) > 0.5) | (np.nan_to_num(Xn).std(-1) < DEAD_UV)
        base = window_features(Xn, self.sfreq)                    # raw (unstandardized)
        lp = None
        if self.reve is not None:
            xt = torch.as_tensor(np.nan_to_num(Xn), dtype=torch.float32, device=self.device)
            lp = self.reve["net"](xt).float().cpu().numpy()
            lp = (lp - self.reve["mu"]) / self.reve["sd"]
        out = []
        for i in range(len(Xn)):                                 # consecutive windows
            p_all = 0.0
            for gi, g in enumerate(self.groups):
                v = base[i] if not g["reve"] else np.concatenate([base[i], lp[i]])
                v = (v - g["mu"]) / g["sd"]
                for c in np.flatnonzero(dead[i]):                # dead channel -> training mean
                    v[:len(self.masks[c])][self.masks[c]] = 0.0
                v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
                self.sums[gi] += v
                if g["dev"]:
                    v = np.concatenate([v, v - self.sums[gi] / (self.k + 1)])
                xt = torch.as_tensor(v[None, None], dtype=torch.float32, device=self.device)
                kt = torch.full((1, 1), self.k, dtype=torch.long, device=self.device)
                p = np.zeros(N_CELLS)
                for j, net in enumerate(g["nets"]):
                    logits, self.h[gi][j] = net(xt, kt, self.h[gi][j])
                    z = logits[0, 0].float().cpu().numpy()
                    if g["head"] == "lattice":
                        p = p + lattice_proba(z, self.k, g["S"])
                    else:
                        q = np.exp(z - z.max())[:g["K"]]             # drop an "already in N2" class
                        p = p + (q / q.sum()) @ g["S"]
                p_all = p_all + p / len(g["nets"])
            p_all = p_all / len(self.groups)
            if self.trim is not None:
                p_all = trim_gate(p_all, self.k, self.q_trim, self.trim["lo"], self.trim["hi"],
                                  self.trim.get("nratio"))
            out.append(decode(p_all, self.k, CELL_VALUES))
            self.k += 1
        return np.clip(np.array(out, dtype=np.float32), 0.0, 600.0)


class Solver(CompetSolver):

    name = "Muse-REVE-GRU-Stream"

    def load_model(self, meta):
        ck = torch.load(meta["submission_dir"] / "muse_v4.pt", map_location="cpu", weights_only=True)
        names = [str(n).strip() for n in meta["ch_names"]]
        order = [names.index(c) if c in names else i for i, c in enumerate(MUSE_CHANNELS)]
        global PHASE
        PHASE = bool(ck["phase"])
        dev_ = meta["device"]
        reve = None
        if "reve" in ck:
            net = REVEWin(int(ck["reve"]["n_classes"]))
            net.load_state_dict({k: v.float() for k, v in ck["reve"]["state"].items()}, strict=True)
            net.backbone.default_pos = ck["reve"]["pos"].float()
            reve = {"net": net.to(dev_).eval(), "mu": ck["reve"]["mu"].numpy(), "sd": ck["reve"]["sd"].numpy()}
        groups = []
        for g in ck["groups"]:
            cfg = g["cfg"]
            dev = bool(cfg.get("dev", False))
            edges = g["edges"].numpy().astype(np.float64)
            K = len(edges) - 1
            head = cfg.get("head", "class")
            n_out = 1 + M_LAT + K if head == "lattice" else K + (1 if cfg.get("post") == "extra" else 0)
            d = len(g["mu"])
            nets = []
            for sd in g["members"]:
                net = SleepGRU(2 * d if dev else d, int(cfg.get("hidden", 96)), int(cfg.get("emb", 64)),
                               float(cfg.get("drop", 0.25)), int(cfg.get("layers", 1)), n_out)
                net.load_state_dict(sd, strict=True)
                nets.append(net.to(dev_).eval())
            groups.append({"dev": dev, "nets": nets, "head": head, "K": K, "S": spread_matrix(edges),
                           "mu": g["mu"].numpy(), "sd": g["sd"].numpy(), "reve": bool(cfg.get("reve", False))})
        trim = {k_: v.numpy().astype(np.float64) for k_, v in ck["trim"].items()} if "trim" in ck else None
        return StreamModel(groups, reve, float(meta["sfreq"]), order, dev_, trim)
