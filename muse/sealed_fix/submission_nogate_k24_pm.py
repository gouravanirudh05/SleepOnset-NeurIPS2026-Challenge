"""Track 03 (Sleep Onset), Muse streamed task - REVE-stacked causal GRU ensemble.

Evaluation streams each recording one 5-s window at a time (B = 1), forward
in time, on a fresh copy of the model whose ``reset_state()`` runs first.
Per recording the model keeps the window count, every GRU's hidden state and
running feature sums, the context models' last L window embeddings, and
P(trimmed start) from the first window.

1. per-window features from raw microvolts (band power, ratios, spectral
   shape, Hjorth, EMG; TP9/AF7/AF8/TP10 plus AF7-AF8 and TP9-TP10);
2. stacked networks give per-window log-probabilities over 21 latency
   classes, used as extra inputs by some groups: REVE-base (El Ouahidi et
   al., NeurIPS 2025) on the current window, and context models (REVE-base
   or CBraMod, Wang et al., ICLR 2025, as window encoders + a causal GRU over
   the last L window embeddings). All re-implemented in plain PyTorch,
   LoRA merged;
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

Only the current and past windows are used. Artifact: ``muse_v5.pt``.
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
K0 = 24                   # assumed windows removed from the recording start (sealed Nov 16 update)
N_HYP = 6                 # 30-s epoch phase hypotheses averaged (the cut need not fall on the 30-s grid)
DEAD_UV = 0.1                # channel std below this (uV) in a window = dead
N_CELLS = 360                # 5-s cells of remaining time, 0-1800 s
CELL_VALUES = 5.0 * np.arange(N_CELLS)
M_LAT = 61                   # lattice points (epoch boundaries ahead)

# ------------------------------------------------------------ features
BANDS = [(0.3, 1), (1, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 15),
         (15, 20), (20, 30)]
N_PER_SIG = 2 * len(BANDS) + 15
SIGNALS = ("TP9", "AF7", "AF8", "TP10", "AF7-AF8", "TP9-TP10")


def _psd(X, sfreq, seg_s=2.0):
    """Hann-window Welch PSD over the last axis -> (freqs, psd)."""
    n = X.shape[-1]
    nper = min(n, int(round(seg_s * sfreq)))
    win = np.hanning(nper)
    starts = sorted({0, n - nper})          # two overlapping segments span the window
    segs = np.stack([X[..., s:s + nper] for s in starts], axis=-2)
    segs = segs - segs.mean(-1, keepdims=True)
    spec = np.abs(np.fft.rfft(segs * win, axis=-1)) ** 2
    return np.fft.rfftfreq(nper, 1.0 / sfreq), spec.mean(-2) / (sfreq * (win ** 2).sum())


def window_features(X, sfreq):
    """(N, 4, T) uV -> (N, 6 * N_PER_SIG) float32 features."""
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    X = X - X.mean(-1, keepdims=True)
    S = np.concatenate([X, X[:, 1:2] - X[:, 2:3], X[:, 0:1] - X[:, 3:4]], axis=1)   # (N, 6, T)
    # 4-s segments resolve the slow-eye-movement band (0.3-1 Hz)
    freqs, psd = _psd(S, sfreq, seg_s=4.0)
    eps = 1e-6
    bp = np.stack([psd[..., (freqs >= lo) & (freqs < hi)].sum(-1) for lo, hi in BANDS], -1) + eps
    keep = (freqs >= 0.3) & (freqs < 30)
    f, p = freqs[keep], psd[..., keep] + eps
    total = p.sum(-1)
    rel = bp / total[..., None]
    hf = psd[..., (freqs >= 30) & (freqs < min(45, sfreq / 2))].sum(-1) + eps   # EMG
    theta = bp[..., 3] + bp[..., 4]
    alpha = bp[..., 5] + bp[..., 6]
    delta = bp[..., 1] + bp[..., 2]
    beta = bp[..., 8] + bp[..., 9]
    cum = np.cumsum(p, -1) / total[..., None]
    sef50 = f[np.argmax(cum >= 0.5, -1)]
    sef90 = f[np.argmax(cum >= 0.9, -1)]
    pn = p / total[..., None]
    ent = -(pn * np.log(pn)).sum(-1) / np.log(len(f))
    cen = (pn * f).sum(-1)
    d1 = np.diff(S, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = S.var(-1) + eps, d1.var(-1) + eps, d2.var(-1) + eps
    mob = np.sqrt(v1 / v0)
    comp = np.sqrt(v2 / v1) / mob
    sd = np.sqrt(v0)
    kurt = ((S ** 4).mean(-1) / sd ** 4)
    p2p = np.ptp(S, -1) + eps
    ll = np.abs(d1).mean(-1) / sd
    feats = np.concatenate([
        np.log(bp), np.log(rel),
        np.stack([np.log(theta / alpha), np.log((delta + theta) / (alpha + beta)),
                  np.log(alpha / total), np.log(hf / total), np.log(total), np.log(hf),
                  sef50, sef90, ent, cen, mob, comp, np.log(kurt + eps), np.log(p2p), ll], -1),
    ], -1)                                                          # (N, 6, N_PER_SIG)
    return feats.reshape(len(X), -1).astype(np.float32)


def feature_names():
    per = ([f"logbp_{lo}-{hi}" for lo, hi in BANDS] + [f"rel_{lo}-{hi}" for lo, hi in BANDS]
           + ["theta/alpha", "dt/ab", "alpha_rel", "hf_rel", "logtotal", "loghf", "sef50",
              "sef90", "entropy", "centroid", "mobility", "complexity", "logkurt", "logp2p",
              "linelen"])
    return [f"{s}:{n}" for s in SIGNALS for n in per]


# ---------------------------------------------------------------- v2 extras
def _lowpass_fft(X, sfreq, hi):
    """Zero-phase FFT low-pass of each window (within-window only, causal per window)."""
    F = np.fft.rfft(X, axis=-1)
    F[..., np.fft.rfftfreq(X.shape[-1], 1.0 / sfreq) > hi] = 0
    return np.fft.irfft(F, n=X.shape[-1], axis=-1)


def window_features_v2(X, sfreq):
    """v1 features + 1-Hz log-PSD bins, 1-s sub-window dynamics, eye-movement and
    inter-channel coupling. (N, 4, T) uV -> (N, D2)."""
    base = window_features(X, sfreq)
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    X = X - X.mean(-1, keepdims=True)
    S = np.concatenate([X, X[:, 1:2] - X[:, 2:3], X[:, 0:1] - X[:, 3:4]], axis=1)
    freqs, psd = _psd(S, sfreq, seg_s=4.0)
    eps = 1e-6
    bins = np.stack([psd[..., (freqs >= f0) & (freqs < f0 + 1)].sum(-1) for f0 in range(1, 31)], -1)
    logpsd = np.log(bins + eps).reshape(len(X), -1)                       # 6 x 30
    # 1-s sub-windows: variability of alpha / theta / total power per raw channel
    n1 = int(round(sfreq))
    m = X.shape[-1] // n1
    sub = X[..., :m * n1].reshape(X.shape[0], X.shape[1], m, n1)
    sub = sub - sub.mean(-1, keepdims=True)
    fs1 = np.fft.rfftfreq(n1, 1.0 / sfreq)
    ps = np.abs(np.fft.rfft(sub * np.hanning(n1), axis=-1)) ** 2
    def band(lo, hi):
        return np.log(ps[..., (fs1 >= lo) & (fs1 < hi)].sum(-1) + eps)  # (N, 4, m)
    dyn = np.concatenate([band(8, 13).std(-1), band(4, 8).std(-1), band(1, 30).std(-1),
                          band(8, 13).max(-1) - band(8, 13).min(-1)], -1)  # (N, 16)
    # eye movements: slow (<1.5 Hz) AF7/AF8 components move in opposite directions
    slow = _lowpass_fft(X[:, 1:3], sfreq, 1.5)
    a, b = slow[:, 0], slow[:, 1]
    corr_ab = (a * b).mean(-1) / (a.std(-1) * b.std(-1) + eps)
    heog = np.log((a - b).var(-1) + eps)
    # broadband inter-channel correlations (6 pairs)
    Z = X / (X.std(-1, keepdims=True) + eps)
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    cc = np.stack([(Z[:, i] * Z[:, j]).mean(-1) for i, j in pairs], -1)
    extra = np.concatenate([logpsd, dyn, corr_ab[:, None], heog[:, None], cc], -1)
    return np.concatenate([base, extra.astype(np.float32)], -1)


def _bandpass_fft(X, sfreq, lo, hi):
    F = np.fft.rfft(X, axis=-1)
    f = np.fft.rfftfreq(X.shape[-1], 1.0 / sfreq)
    F[..., (f < lo) | (f > hi)] = 0
    return np.fft.irfft(F, n=X.shape[-1], axis=-1)


def transient_features(X, sfreq):
    """N2 hallmarks at sub-second resolution, per raw channel (N, 4, T) -> (N, 12):
    sigma (11-16 Hz) envelope burstiness (spindles), its peak vs broadband
    power, and the peak-to-peak of the 0.5-2 Hz component (K-complexes)."""
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    X = X - X.mean(-1, keepdims=True)
    eps = 1e-6
    sig = _bandpass_fft(X, sfreq, 11.0, 16.0) ** 2
    n = max(1, int(round(0.5 * sfreq)))
    kern = np.ones(n) / n
    env = np.apply_along_axis(lambda v: np.convolve(v, kern, mode="valid"), -1, sig)
    burst = np.log(env.max(-1) + eps) - np.log(np.median(env, -1) + eps)
    peak = np.log(env.max(-1) + eps) - np.log(X.var(-1) + eps)
    slow = _bandpass_fft(X, sfreq, 0.5, 2.0)
    kc = np.log(np.ptp(slow, -1) + eps)
    return np.concatenate([burst, peak, kc], -1).astype(np.float32)       # feature-major


def window_features_v3(X, sfreq):
    return np.concatenate([window_features(X, sfreq), transient_features(X, sfreq)], -1)


def channel_masks(d):
    """(4, d) bool: which features depend on each Muse channel (TP9, AF7, AF8,
    TP10), for v1 (d=210) or v2 (d=414) features; used to simulate dropout."""
    sig_ch = [{0}, {1}, {2}, {3}, {1, 2}, {0, 3}]
    cols = [sig_ch[s] for s in range(6) for _ in range(N_PER_SIG)]          # v1 block
    if d == len(cols) + 16:                                                 # v1 + start features
        cols += [{c} for _ in range(4) for c in range(4)]
    elif d == len(cols) + 6 * N_ROLL_PER_SIG:                               # v1 + rolling 30 s
        cols += [sig_ch[s] for s in range(6) for _ in range(N_ROLL_PER_SIG)]
    elif d == len(cols) + 12:                                               # v3 transients
        cols += [{c} for _ in range(3) for c in range(4)]
    elif d > len(cols):
        cols += [sig_ch[s] for s in range(6) for _ in range(30)]           # log-PSD bins
        cols += [{c} for _ in range(4) for c in range(4)]                   # sub-window dyn
        cols += [{1, 2}, {1, 2}]                                            # eye movements
        cols += [{i, j} for i, j in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]]
    assert len(cols) == d, (len(cols), d)
    return np.array([[c in s for s in cols] for c in range(4)])


# ------------------------------------------------- rolling 30-s spectral features
ROLL_WINDOWS = 6           # current window + 5 previous = the last 30 s
N_ROLL_PER_SIG = 2 * len(BANDS) + 6


def _welch_long(X, sfreq, seg_s=4.0):
    """Welch PSD with 50%-overlap segments covering the whole signal."""
    n = X.shape[-1]
    nper = min(n, int(round(seg_s * sfreq)))
    starts = sorted(set(list(range(0, n - nper + 1, nper // 2)) + [n - nper]))
    win = np.hanning(nper)
    segs = np.stack([X[..., s:s + nper] for s in starts], axis=-2)
    segs = segs - segs.mean(-1, keepdims=True)
    spec = np.abs(np.fft.rfft(segs * win, axis=-1)) ** 2
    return np.fft.rfftfreq(nper, 1.0 / sfreq), spec.mean(-2) / (sfreq * (win ** 2).sum())


def rolling_features(X, sfreq):
    """(N, 4, T_long) uV, the last <=30 s ending with the current window ->
    (N, 6 * N_ROLL_PER_SIG): band and relative power, theta/alpha, alpha
    fraction, total and EMG power, SEF90 and spectral entropy of the 4
    channels and the two bipolar derivations."""
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    X = X - X.mean(-1, keepdims=True)
    S = np.concatenate([X, X[:, 1:2] - X[:, 2:3], X[:, 0:1] - X[:, 3:4]], axis=1)
    freqs, psd = _welch_long(S, sfreq)
    eps = 1e-6
    bp = np.stack([psd[..., (freqs >= lo) & (freqs < hi)].sum(-1) for lo, hi in BANDS], -1) + eps
    keep = (freqs >= 0.3) & (freqs < 30)
    f, p = freqs[keep], psd[..., keep] + eps
    total = p.sum(-1)
    hf = psd[..., (freqs >= 30) & (freqs < min(45, sfreq / 2))].sum(-1) + eps
    theta, alpha = bp[..., 3] + bp[..., 4], bp[..., 5] + bp[..., 6]
    cum = np.cumsum(p, -1) / total[..., None]
    sef90 = f[np.argmax(cum >= 0.9, -1)]
    pn = p / total[..., None]
    ent = -(pn * np.log(pn)).sum(-1) / np.log(len(f))
    feats = np.concatenate([np.log(bp), np.log(bp / total[..., None]),
                            np.stack([np.log(theta / alpha), np.log(alpha / total), np.log(total),
                                      np.log(hf), sef90, ent], -1)], -1)
    return feats.reshape(len(X), -1).astype(np.float32)


# ------------------------------------------------------ recording-start features
N_START = 16


def start_features(first, sfreq):
    """(4, T) first window of the recording, uV -> (16,) per channel:
    log |first sample|, log |mean of the first second|, log std of the first
    second, drift over the window (uV/s). A fresh device start (settling
    transient) and a trimmed recording look very different here."""
    x = np.nan_to_num(np.asarray(first, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n1 = max(2, int(round(sfreq)))
    t = np.arange(x.shape[-1]) / sfreq
    slope = ((t - t.mean()) * (x - x.mean(-1, keepdims=True))).sum(-1) / ((t - t.mean()) ** 2).sum()
    return np.concatenate([np.log(np.abs(x[:, 0]) + 1e-3), np.log(np.abs(x[:, :n1].mean(-1)) + 1e-3),
                           np.log(x[:, :n1].std(-1) + 1e-3), np.sign(slope) * np.log1p(np.abs(slope))]
                          ).astype(np.float32)


N_START_V2 = 32


def start_features_v2(first, sfreq):
    """start_features + per channel (column = 4 * j + channel, like start_features):
    log |window mean| (DC offset), log |mean of the first 0.25 s - mean of 1-2 s|,
    log max |x| over the first second, log |second-half mean - first-half mean|."""
    x = np.nan_to_num(np.asarray(first, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    q, s1, h = max(1, int(round(0.25 * sfreq))), max(2, int(round(sfreq))), x.shape[-1] // 2
    L = lambda v: np.log(np.abs(v) + 1e-3)
    return np.concatenate([start_features(first, sfreq), L(x.mean(-1)),
                           L(x[:, :q].mean(-1) - x[:, s1:2 * s1].mean(-1)), L(np.abs(x[:, :s1]).max(-1)),
                           L(x[:, h:].mean(-1) - x[:, :h].mean(-1))]).astype(np.float32)


def device_start(first, dead=None):
    """A fresh device start: some live channel's first sample is ~0 uV (zero-initialised
    acquisition filter). True for 337 of 463 on-grid and none of the 77 trimmed recordings."""
    x0 = np.asarray(first, dtype=np.float64)[:, 0]
    ok = np.isfinite(x0) if dead is None else np.isfinite(x0) & ~np.asarray(dead)
    return bool(np.any(ok & (np.abs(np.nan_to_num(x0)) < 1e-3)))



# ------------------------------------------------------------ stacked networks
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

    def __init__(self, n_classes=21, embed_dim=512, heads=8, freqs=4):
        super().__init__()                      # REVE-large: embed_dim 1216, heads 19, freqs 5
        self.backbone = REVEEncoder(embed_dim=embed_dim, heads=heads, freqs=freqs)
        self.norm = nn.LayerNorm(embed_dim)
        self.amp = nn.Sequential(nn.Linear(4, 32), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(embed_dim + 32, n_classes))

    def forward(self, x):
        x = F.interpolate(x.float(), size=1000, mode="linear", align_corners=False)
        m, s = x.mean(-1, keepdim=True), x.std(-1, keepdim=True).clamp_min(1e-3)
        z = ((x - m) / s).clamp(-15, 15)
        f = self.backbone(z)
        h = self.norm(f.reshape(f.shape[0], -1, f.shape[-1]).mean(1))
        la = torch.log(s.squeeze(-1))
        return F.log_softmax(self.head(torch.cat([h, self.amp((la - 2.0) / 1.5)], -1)), -1)



# ------------------------------------------------------------ CBraMod encoder
class CrissCrossLayer(nn.Module):
    """Pre-norm layer: half the width attends across channels, half across patches."""

    def __init__(self, d_model=200, nhead=8, dim_feedforward=800):
        super().__init__()
        self.self_attn_s = nn.MultiheadAttention(d_model // 2, nhead // 2, batch_first=True)
        self.self_attn_t = nn.MultiheadAttention(d_model // 2, nhead // 2, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        b, c, n, d = x.shape
        y = self.norm1(x)
        xs = y[..., :d // 2].permute(0, 2, 1, 3).reshape(b * n, c, d // 2)
        xt = y[..., d // 2:].reshape(b * c, n, d // 2)
        xs = self.self_attn_s(xs, xs, xs, need_weights=False)[0]
        xt = self.self_attn_t(xt, xt, xt, need_weights=False)[0]
        xs = xs.reshape(b, n, c, d // 2).permute(0, 2, 1, 3)
        xt = xt.reshape(b, c, n, d // 2)
        x = x + torch.cat([xs, xt], -1)
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))


class CBraPatch(nn.Module):
    def __init__(self, patch_size=200, d_model=200):
        super().__init__()
        self.positional_encoding = nn.Sequential(
            nn.Conv2d(d_model, d_model, (19, 7), padding=(9, 3), groups=d_model))
        self.mask_encoding = nn.Parameter(torch.zeros(patch_size), requires_grad=False)
        self.proj_in = nn.Sequential(
            nn.Conv2d(1, 25, (1, 49), (1, 25), (0, 24)), nn.GroupNorm(5, 25), nn.GELU(),
            nn.Conv2d(25, 25, (1, 3), (1, 1), (0, 1)), nn.GroupNorm(5, 25), nn.GELU(),
            nn.Conv2d(25, 25, (1, 3), (1, 1), (0, 1)), nn.GroupNorm(5, 25), nn.GELU())
        self.spectral_proj = nn.Sequential(nn.Linear(patch_size // 2 + 1, d_model), nn.Dropout(0.0))

    def forward(self, x):                                   # (b, c, n, p)
        b, c, n, p = x.shape
        e = self.proj_in(x.reshape(b, 1, c * n, p))         # (b, 25, c*n, 8)
        e = e.reshape(b, 25, c, n, -1).permute(0, 2, 3, 1, 4).reshape(b, c, n, -1)
        spec = torch.abs(torch.fft.rfft(x.reshape(b * c * n, p), dim=-1, norm="forward"))
        e = e + self.spectral_proj(spec.reshape(b, c, n, -1))
        pe = self.positional_encoding(e.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return e + pe


class CBraEncoderLayers(nn.Module):
    def __init__(self, n_layer=12):
        super().__init__()
        self.layers = nn.ModuleList([CrissCrossLayer() for _ in range(n_layer)])

    def forward(self, x):
        for m in self.layers:
            x = m(x)
        return x


class CBraModEncoder(nn.Module):
    """CBraMod: (B, C, T@200Hz) -> features (B, C, T/200, 200)."""

    def __init__(self, patch_size=200):
        super().__init__()
        self.patch_size = patch_size
        self.patch_embedding = CBraPatch(patch_size)
        self.encoder = CBraEncoderLayers()
        self.proj_out = nn.Sequential(nn.Linear(200, 200))

    def forward(self, x):
        b, c, t = x.shape
        x = x.reshape(b, c, t // self.patch_size, self.patch_size)
        return self.proj_out(self.encoder(self.patch_embedding(x)))


# ------------------------------------------------------------ context model
def prep_window(x):
    """(B, 4, 640) uV -> z-scored 200-Hz windows + per-channel log amplitude."""
    x = F.interpolate(x.float(), size=1000, mode="linear", align_corners=False)
    m, s = x.mean(-1, keepdim=True), x.std(-1, keepdim=True).clamp_min(1e-3)
    return ((x - m) / s).clamp(-15, 15), torch.log(s.squeeze(-1))


class WinEncoder(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.kind = enc
        self.backbone = REVEEncoder() if enc == "reve" else CBraModEncoder()
        d = 512 if enc == "reve" else 800
        self.norm = nn.LayerNorm(d)
        self.amp = nn.Sequential(nn.Linear(4, 32), nn.GELU())

    def forward(self, x):
        z, la = prep_window(x)
        f = self.backbone(z)
        h = f.reshape(f.shape[0], -1, f.shape[-1]).mean(1) if self.kind == "reve" else f.mean(2).flatten(1)
        return torch.cat([self.norm(h), self.amp((la - 2.0) / 1.5)], -1)


class CtxNet(nn.Module):
    """Window encoder + causal GRU over the embeddings of the last L windows."""

    def __init__(self, enc, n_classes=21, hid=192):
        super().__init__()
        self.enc = WinEncoder(enc)
        d = 544 if enc == "reve" else 832
        self.proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, hid), nn.GELU())
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hid, n_classes))

    def embed(self, x):                                     # (B, 4, 640) -> (B, hid)
        return self.proj(self.enc(x))

    def temporal(self, e):                                  # (B, T, hid) -> (B, T, K) logits
        return self.head(self.gru(e)[0])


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


def lattice_proba_hyp(Z, ks, S_cont):
    """lattice_proba summed over phase hypotheses: rows of Z at window indices ks."""
    z = Z.astype(np.float64)
    pi = 1.0 / (1.0 + np.exp(-z[:, :1]))
    lat = np.exp(z[:, 1:1 + M_LAT] - z[:, 1:1 + M_LAT].max(1, keepdims=True))
    lat /= lat.sum(1, keepdims=True)
    cont = np.exp(z[:, 1 + M_LAT:] - z[:, 1 + M_LAT:].max(1, keepdims=True))
    cont /= cont.sum(1, keepdims=True)
    c = (-(ks[:, None] + 1)) % 6 + 6 * np.arange(M_LAT)[None]
    P = np.zeros((len(ks), N_CELLS))
    np.add.at(P, (np.repeat(np.arange(len(ks)), M_LAT), np.minimum(c, N_CELLS - 1).ravel()),
              (lat * (c < N_CELLS)).ravel())
    P /= np.maximum(P.sum(1, keepdims=True), 1e-12)
    return (pi * P + (1 - pi) * (cont @ S_cont)).sum(0)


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



def stack_sources(cfg):
    r = cfg.get("reve", False)
    return ["muse_reve/reve"] if r is True else list(r or [])


class StreamModel:
    """Stateful per-recording predictor (deepcopy-safe; networks are shared)."""

    def __init__(self, groups, stack, sfreq, order, device, trim=None):
        self.groups, self.stack, self.trim = groups, stack, trim
        self.sfreq, self.order, self.device = sfreq, order, device
        self.masks = channel_masks(N_PER_SIG * len(SIGNALS))
        self.reset_state()

    def reset_state(self):
        self.k = K0
        self.q_trim = 0.0
        self.sums = [np.zeros(len(g["mu"])) for g in self.groups]
        self.esum = [np.zeros((N_HYP, len(g["mu"]))) for g in self.groups]   # current 30-s epoch, per phase
        self.prev = [np.zeros((N_HYP, len(g["mu"]))) for g in self.groups]   # previous complete epoch mean
        self.h = [[None] * len(g["nets"]) for g in self.groups]
        self.ctx = {n: [] for n in self.stack}

    def __deepcopy__(self, memo):
        new = copy.copy(self)
        new.sums = [s.copy() for s in self.sums]
        new.esum = [s.copy() for s in self.esum]
        new.prev = [s.copy() for s in self.prev]
        new.h = [[None if h is None else h.clone() for h in hs] for hs in self.h]
        new.ctx = {n: list(v) for n, v in self.ctx.items()}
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
        lps = {}
        if self.stack:
            xt = torch.as_tensor(np.nan_to_num(Xn), dtype=torch.float32, device=self.device)
            for name, s in self.stack.items():
                if s["kind"] == "win":
                    lp = s["net"](xt).float()
                else:                                            # sliding context of L windows
                    e, buf, rows = s["net"].embed(xt), self.ctx[name], []
                    for i in range(len(e)):
                        buf.append(e[i])
                        if len(buf) > s["L"]:
                            del buf[0]
                        z = s["net"].temporal(torch.stack(buf)[None])[0, -1]
                        rows.append(F.log_softmax(z.float(), -1))
                    lp = torch.stack(rows)
                lps[name] = (lp.cpu().numpy() - s["mu"]) / s["sd"]
        out = []
        for i in range(len(Xn)):                                 # consecutive windows
            p_all = 0.0
            for gi, g in enumerate(self.groups):
                v = np.concatenate([base[i]] + [lps[n][i] for n in g["src"]])
                v = (v - g["mu"]) / g["sd"]
                for c in np.flatnonzero(dead[i]):                # dead channel -> training mean
                    v[:len(self.masks[c])][self.masks[c]] = 0.0
                v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
                self.sums[gi] += v
                ks = self.k + np.arange(N_HYP)                   # hypothesis o: window index k + o
                new = ks % 6 == 0                                # a new scoring epoch starts
                if new.any():
                    self.prev[gi][new & (ks > 0)] = self.esum[gi][new & (ks > 0)] / 6.0
                    self.esum[gi][new] = 0.0
                self.esum[gi] += v
                V = np.repeat(v[None], N_HYP, 0)
                if g["dev"]:                                     # deviations from causal references
                    cum = self.sums[gi] / (self.k + 1)
                    ref = {"cum": np.repeat(cum[None], N_HYP, 0),
                           "ep": self.esum[gi] / (ks % 6 + 1)[:, None],
                           "pep": np.where((ks >= 6)[:, None], self.prev[gi], cum[None])}
                    V = np.concatenate([V] + [V - ref[m] for m in g["dev"]], 1)
                same = not any(m_ in ("ep", "pep") for m_ in g["dev"])   # inputs identical across phases
                xt = torch.as_tensor((V[:1] if same else V)[:, None], dtype=torch.float32, device=self.device)
                kt = torch.as_tensor(ks[:, None], dtype=torch.long, device=self.device)
                tf = time_feats(kt)
                p = np.zeros(N_CELLS)
                for j, net in enumerate(g["nets"]):
                    e = net.inp(xt)
                    if same:
                        e = e.expand(N_HYP, -1, -1)
                    e = torch.cat([e, tf], -1)
                    o_, self.h[gi][j] = net.gru(e, self.h[gi][j])
                    logits = net.head(torch.cat([o_, e], -1))
                    Z = logits[:, 0].float().cpu().numpy()
                    if g["head"] == "lattice":
                        p = p + lattice_proba_hyp(Z, ks, g["S"])
                    else:
                        q = np.exp(Z - Z.max(1, keepdims=True))[:, :g["K"]]   # drop "already in N2"
                        p = p + (q / q.sum(1, keepdims=True)).sum(0) @ g["S"]
                p_all = p_all + p / (len(g["nets"]) * N_HYP)
            p_all = p_all / len(self.groups)
            if self.trim is not None:
                p_all = trim_gate(p_all, self.k, self.q_trim, self.trim["lo"], self.trim["hi"],
                                  self.trim.get("nratio"))
            out.append(decode(p_all, self.k, CELL_VALUES))
            self.k += 1
        return np.clip(np.array(out, dtype=np.float32), 0.0, 600.0)


class Solver(CompetSolver):

    name = "Muse-Stacked-GRU-Stream"

    def load_model(self, meta):
        ck = torch.load(meta["submission_dir"] / "muse_v5.pt", map_location="cpu", weights_only=True)
        names = [str(n).strip() for n in meta["ch_names"]]
        order = [names.index(c) if c in names else i for i, c in enumerate(MUSE_CHANNELS)]
        global PHASE
        PHASE = bool(ck["phase"])
        dev_ = meta["device"]
        stack = {}
        for name, s in ck.get("stack", {}).items():
            nc = int(s["n_classes"])
            arch = {k_: int(v) for k_, v in s.get("arch", {}).items()}
            net = REVEWin(nc, **arch) if s["kind"] == "win" else CtxNet(s["enc"], nc)
            net.load_state_dict({k: v.float() for k, v in s["state"].items()}, strict=True)
            if "pos" in s:
                (net.backbone if s["kind"] == "win" else net.enc.backbone).default_pos = s["pos"].float()
            stack[name] = {"net": net.to(dev_).eval(), "kind": s["kind"], "L": int(s["L"]),
                           "mu": s["mu"].numpy(), "sd": s["sd"].numpy()}
        groups = []
        for g in ck["groups"]:
            cfg = g["cfg"]
            dev = cfg.get("dev", False)                  # True = running mean, or "+"-joined modes
            dev = [] if not dev else ["cum"] if dev is True else str(dev).split("+")
            edges = g["edges"].numpy().astype(np.float64)
            K = len(edges) - 1
            head = cfg.get("head", "class")
            n_out = 1 + M_LAT + K if head == "lattice" else K + (1 if cfg.get("post") == "extra" else 0)
            d = len(g["mu"])
            nets = []
            for sd in g["members"]:
                net = SleepGRU((1 + len(dev)) * d, int(cfg.get("hidden", 96)), int(cfg.get("emb", 64)),
                               float(cfg.get("drop", 0.25)), int(cfg.get("layers", 1)), n_out)
                net.load_state_dict(sd, strict=True)
                nets.append(net.to(dev_).eval())
            groups.append({"dev": dev, "nets": nets, "head": head, "K": K, "S": spread_matrix(edges),
                           "mu": g["mu"].numpy(), "sd": g["sd"].numpy(), "src": stack_sources(cfg)})
        trim = None   # sealed stream no longer starts at device start (Nov 16 update): trim gate off
        return StreamModel(groups, stack, float(meta["sfreq"]), order, dev_, trim)
