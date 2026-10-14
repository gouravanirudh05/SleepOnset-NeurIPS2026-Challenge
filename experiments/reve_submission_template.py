"""Track 03 (Sleep Onset) - fine-tuned REVE (+ optional spectral ensemble).

Self-contained inference code, per the Submission Guide:

- REVE-base encoder (El Ouahidi et al., NeurIPS 2025), fully fine-tuned on
  the Sleep-EDF training subjects. The architecture is re-implemented below in
  plain PyTorch (parameter-identical to braindecode 1.8.1's REVE, verified to
  give bit-identical features) so the submission does not depend on the
  worker's braindecode version. Electrode coordinates come from REVE's public
  position bank, shipped as ``reve_positions.json``.
- Mean-pooled token features -> LayerNorm (+ optional amplitude features)
  -> linear head over 18 latency classes, temperature-scaled on validation.
- Optional ensemble with a handcrafted spectral logistic regression.
- Prediction = weighted median of the class posterior with bin weights
  severity / train prior: the Bayes decision for the binned MAE.

Artifacts read from ``meta["submission_dir"]``: ``reve_sleep.pt``,
``model.npz``, ``reve_positions.json``. Imports: torch, numpy only.
``predict(X)``: ``(B, C, T)`` -> ``(B,)`` float seconds in [0, 600].
"""

import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from benchmark_utils.base_solver import CompetSolver

# Warm-up ranks unweighted bMAE; use "w_severity" for the sealed W-bMAE.
DECODE_WEIGHTS = "w_bmae"
BIN_EDGES = np.array([0.0, 40.0, 90.0, 300.0, 600.0])
REVE_SFREQ = 200.0


# ------------------------------------------------------------- REVE encoder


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
        names = [str(n).removeprefix("EEG ").split("-", 1)[0].strip() for n in ch_names]
        missing = [n for n in names if n not in bank]
        if missing:
            raise ValueError(f"REVE position bank has no entry for {missing}")
        self.default_pos = torch.tensor([bank[n] for n in names], dtype=torch.float32)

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


class REVESleep(nn.Module):
    """Same module layout as the training wrapper (encoder/norm/head)."""

    def __init__(self, n_classes, amp):
        super().__init__()
        self.backbone = REVEEncoder()
        self.norm = nn.LayerNorm(512)
        self.amp = amp
        self.register_buffer("amp_mu", torch.zeros(2))
        self.register_buffer("amp_sd", torch.ones(2))
        self.head = nn.Sequential(nn.Dropout(0.1),
                                  nn.Linear(512 + (2 if amp else 0), n_classes))

    def forward(self, x):
        m = x.mean(-1, keepdim=True)
        s = x.std(-1, keepdim=True).clamp_min(1e-6)
        z = ((x - m) / s).clamp(-15, 15)
        f = self.backbone(z)
        h = self.norm(f.reshape(f.shape[0], -1, f.shape[-1]).mean(1))
        if self.amp:
            ls = torch.log(s.squeeze(-1))
            a = torch.stack([ls.mean(1), ls.std(1, unbiased=False)], -1)
            h = torch.cat([h, (a - self.amp_mu) / self.amp_sd], -1)
        return self.head(h)


# ------------------------------------------------- spectral features (opt.)
def _welch(X, sfreq, seg_s=2.0):
    n = X.shape[-1]
    nper = min(n, int(round(seg_s * sfreq)))
    step = nper // 2
    win = np.hanning(nper)
    segs = np.stack([X[..., s:s + nper] for s in range(0, n - nper + 1, step)],
                    axis=-2)
    segs = segs - segs.mean(-1, keepdims=True)
    spec = np.abs(np.fft.rfft(segs * win, axis=-1)) ** 2
    psd = spec.mean(-2) / (sfreq * (win ** 2).sum())
    return np.fft.rfftfreq(nper, 1.0 / sfreq), psd


def spectral_features(X, sfreq):
    """(N, C, T) -> (N, 2F): per-channel features pooled by mean and std."""
    X = np.asarray(X, dtype=np.float64)
    freqs, psd = _welch(X, sfreq)
    keep = (freqs >= 0.5) & (freqs <= 40)
    f, p = freqs[keep], psd[..., keep] + 1e-12
    total = p.sum(-1)
    bp = np.stack([p[..., (f >= lo) & (f < hi)].sum(-1) for lo, hi in BANDS],
                  axis=-1)
    rel = bp / total[..., None]

    def band(lo, hi):
        return p[..., (f >= lo) & (f < hi)].sum(-1)

    delta, theta, alpha = band(0.5, 4), band(4, 8), band(8, 12)
    sigma, beta = band(12, 16), band(16, 30)
    ratios = np.stack([theta / alpha, delta / beta, theta / beta,
                       (delta + theta) / (alpha + beta), alpha / total,
                       sigma / total, (theta + alpha) / beta], axis=-1)
    cum = np.cumsum(p, -1) / total[..., None]
    sef50 = f[np.argmax(cum >= 0.5, axis=-1)]
    sef90 = f[np.argmax(cum >= 0.9, axis=-1)]
    pn = p / total[..., None]
    entropy = -(pn * np.log(pn)).sum(-1) / np.log(len(f))
    centroid = (pn * f).sum(-1)

    d1 = np.diff(X, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = X.var(-1) + 1e-12, d1.var(-1) + 1e-12, d2.var(-1) + 1e-12
    mobility = np.sqrt(v1 / v0)
    complexity = np.sqrt(v2 / v1) / mobility
    xc = X - X.mean(-1, keepdims=True)
    sd = xc.std(-1) + 1e-12
    kurt = (xc ** 4).mean(-1) / sd ** 4
    skew = (xc ** 3).mean(-1) / sd ** 3
    line = np.abs(d1).mean(-1) / sd
    zcr = (np.diff(np.sign(xc), axis=-1) != 0).mean(-1) * sfreq
    p2p = np.log(np.ptp(X, -1) + 1e-6)
    q = np.percentile(np.abs(xc), [50, 95, 99], axis=-1)

    per_ch = np.concatenate([
        np.log(bp), np.log(rel), np.log(ratios),
        np.stack([np.log(total), sef50, sef90, entropy, centroid,
                  np.log(v0), mobility, complexity, np.log(kurt), skew,
                  line, zcr, p2p], -1),
        np.log(np.moveaxis(q, 0, -1) + 1e-6),
    ], axis=-1).astype(np.float32)                      # (N, C, F)
    return np.concatenate([per_ch.mean(1), per_ch.std(1)], axis=-1)




# ------------------------------------------------------------------- model
class SleepOnsetModel:
    def __init__(self, net, params, sfreq, device):
        self.net, self.p = net, params
        self.sfreq, self.device = sfreq, device
        values = params["class_values"]
        bins = np.clip(np.digitize(values, BIN_EDGES[1:-1]), 0, 3)
        self.order = np.argsort(values)
        self.values = values[self.order]
        self.class_w = params[DECODE_WEIGHTS][bins][self.order]
        self.w_spec = float(params["w_spectral"])

    def _decode(self, proba):
        w = proba[:, self.order] * self.class_w[None, :]
        cw = np.cumsum(w, axis=1)
        return self.values[np.argmax(cw >= cw[:, -1:] / 2.0, axis=1)]

    @torch.inference_mode()
    def predict(self, X):
        X = torch.as_tensor(X, dtype=torch.float32).to(self.device)
        n = int(round(X.shape[-1] * REVE_SFREQ / self.sfreq))
        x = F.interpolate(X, size=n, mode="linear", align_corners=False).clamp(-20, 20)
        logits = self.net(x).float() / float(self.p["temperature"])
        proba = F.softmax(logits, -1).cpu().numpy()
        if self.w_spec > 0:
            z = (spectral_features(X.cpu().numpy(), self.sfreq)
                 - self.p["spec_mean"]) / self.p["spec_std"]
            lg = z @ self.p["lr_coef"].T + self.p["lr_intercept"]
            lg -= lg.max(1, keepdims=True)
            p_spec = np.exp(lg)
            p_spec /= p_spec.sum(1, keepdims=True)
            proba = (1 - self.w_spec) * proba + self.w_spec * p_spec
        pred = self._decode(proba)
        return np.clip(pred, 0.0, 600.0).astype(np.float32)   # (B,) seconds


class Solver(CompetSolver):

    name = "REVE-FT-Sleep"

    def load_model(self, meta):
        folder = meta["submission_dir"]
        with np.load(folder / "model.npz") as f:
            params = {k: f[k] for k in f.files}
        net = REVESleep(len(params["class_values"]), bool(params["amp"]))
        state = torch.load(folder / "reve_sleep.pt", map_location="cpu",
                           weights_only=True)
        net.load_state_dict({k: v.float() if v.is_floating_point() else v
                             for k, v in state.items()}, strict=True)
        net.backbone.set_positions(meta["ch_names"],
                                   folder / "reve_positions.json")
        net = net.to(meta["device"]).eval()
        return SleepOnsetModel(net, params, float(meta["sfreq"]), meta["device"])
