"""Track 03 (Sleep Onset) — spectral logistic regression + CNN ensemble.

Self-contained inference code, per the Submission Guide. Both models output
a distribution over 18 latency classes; their weighted average is decoded
into the point prediction that minimises the expected binned MAE (a weighted
median, each metric bin weighted by ``severity / train prior``).

- Handcrafted sleep-EEG features (band powers, ratios, spectral shape,
  Hjorth, amplitude stats), computed per channel then pooled (mean, std)
  across channels -> works for any channel count and sampling rate.
- A small 1-D CNN shared across channels on 100 Hz-resampled EEG, fused with
  the same pooled features.

Artifacts (read from ``meta["submission_dir"]``): ``model.npz`` (plain numpy
arrays) and ``cnn.pt`` (torch state dict). Imports: torch, numpy only.
``predict(X)``: ``(B, C, T)`` -> ``(B,)`` float seconds in [0, 600].
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from benchmark_utils.base_solver import CompetSolver

# Warm-up ranks unweighted bMAE; switch to "w_severity" for the sealed
# phase's severity-weighted W-bMAE.
DECODE_WEIGHTS = "w_bmae"
BIN_EDGES = np.array([0.0, 40.0, 90.0, 300.0, 600.0])
BANDS = [(0.5, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 14),
         (14, 16), (16, 20), (20, 24), (24, 30), (30, 40)]
CNN_SFREQ = 100.0


# ---------------------------------------------------------------- features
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


# --------------------------------------------------------------------- CNN
class ChannelEncoder(nn.Module):
    def __init__(self, width=64, dropout=0.3):
        super().__init__()
        w = width

        def block(cin, cout, k, pool):
            return nn.Sequential(
                nn.Conv1d(cin, cout, k, padding=k // 2, bias=False),
                nn.BatchNorm1d(cout), nn.GELU(), nn.MaxPool1d(pool))

        self.net = nn.Sequential(
            nn.Conv1d(1, w, 25, stride=3, padding=12, bias=False),
            nn.BatchNorm1d(w), nn.GELU(), nn.MaxPool1d(2),
            block(w, w, 9, 2), block(w, 2 * w, 9, 2),
            block(2 * w, 2 * w, 7, 2), nn.Dropout(dropout),
        )
        self.out_dim = 4 * w

    def forward(self, x):
        h = self.net(x)
        return torch.cat([h.mean(-1), h.amax(-1)], dim=-1)


class SleepNet(nn.Module):
    def __init__(self, n_classes, n_spec, width=64, dropout=0.3):
        super().__init__()
        self.enc = ChannelEncoder(width, dropout)
        self.n_spec = n_spec
        self.spec = nn.Sequential(nn.Linear(n_spec, 128), nn.GELU(),
                                  nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(self.enc.out_dim + 128, 256),
                                  nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(256, n_classes))

    def forward(self, x, spec):
        B, C, T = x.shape
        h = self.enc(x.reshape(B * C, 1, T)).reshape(B, C, -1).mean(1)
        return self.head(torch.cat([h, self.spec(spec)], -1))


def cnn_input(X, sfreq):
    n = int(round(X.shape[-1] * CNN_SFREQ / sfreq))
    x = F.interpolate(X, size=n, mode="linear", align_corners=False)
    scale = x.abs().median(-1, keepdim=True).values.clamp_min(1e-3)
    return (x / scale).clamp(-50, 50)


# ------------------------------------------------------------------- model
class SpecCNNEnsemble:
    def __init__(self, params, cnn, sfreq, device):
        self.p = params
        self.cnn = cnn
        self.sfreq = sfreq
        self.device = device
        values = params["class_values"]
        bins = np.clip(np.digitize(values, BIN_EDGES[1:-1]), 0, 3)
        self.order = np.argsort(values)
        self.values = values[self.order]
        self.class_w = params[DECODE_WEIGHTS][bins][self.order]

    def _decode(self, proba):
        w = proba[:, self.order] * self.class_w[None, :]
        cw = np.cumsum(w, axis=1)
        return self.values[np.argmax(cw >= cw[:, -1:] / 2.0, axis=1)]

    @torch.inference_mode()
    def predict(self, X):
        X = torch.as_tensor(X, dtype=torch.float32)
        z = (spectral_features(X.cpu().numpy(), self.sfreq)
             - self.p["spec_mean"]) / self.p["spec_std"]
        logits = z @ self.p["lr_coef"].T + self.p["lr_intercept"]
        logits -= logits.max(1, keepdims=True)
        p_lr = np.exp(logits)
        p_lr /= p_lr.sum(1, keepdims=True)

        zt = torch.as_tensor(z, dtype=torch.float32, device=self.device)
        x = cnn_input(X.to(self.device), self.sfreq)
        p_cnn = F.softmax(self.cnn(x, zt), -1).cpu().numpy()

        w = float(self.p["w_logreg"])
        pred = self._decode(w * p_lr + (1 - w) * p_cnn)
        return np.clip(pred, 0.0, 600.0).astype(np.float32)   # (B,) seconds


class Solver(CompetSolver):

    name = "SpecCNN-Sleep"

    def load_model(self, meta):
        folder = meta["submission_dir"]
        with np.load(folder / "model.npz") as f:
            params = {k: f[k] for k in f.files}
        cnn = SleepNet(len(params["class_values"]), params["spec_mean"].shape[0])
        cnn.load_state_dict(torch.load(folder / "cnn.pt",
                                       map_location=meta["device"],
                                       weights_only=True))
        cnn = cnn.to(meta["device"]).eval()
        return SpecCNNEnsemble(params, cnn, float(meta["sfreq"]),
                               meta["device"])
