"""Shared helpers for Track 03 experiments: features, metrics, decoding.

Everything here is numpy-only and sampling-rate agnostic (bands are in Hz),
so the feature code can be pasted verbatim into a self-contained
``submission.py`` and still works on 4-channel 128 Hz Muse windows.
"""

import numpy as np

BIN_EDGES = np.array([0.0, 40.0, 90.0, 300.0, 600.0])
# Sealed-phase severity weights for the four bins (W-bMAE).
SEVERITY = np.array([10.0, 5.0, 3.0, 1.0])

BANDS = [(0.5, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 14),
         (14, 16), (16, 20), (20, 24), (24, 30), (30, 40)]


# ---------------------------------------------------------------- metrics
def bin_index(y):
    idx = np.digitize(y, BIN_EDGES[1:-1], right=False)
    return np.clip(idx, 0, len(BIN_EDGES) - 2)


def bmae(y, p, weights=None):
    """Per-bin MAE averaged over bins (``weights`` -> severity-weighted)."""
    idx, err = bin_index(y), np.abs(np.asarray(p) - y)
    maes = np.array([err[idx == b].mean() for b in range(4)])
    w = np.ones(4) if weights is None else np.asarray(weights, float)
    return float((maes * w).sum() / w.sum())


def per_bin(y, p):
    idx, err = bin_index(y), np.abs(np.asarray(p) - y)
    return np.array([err[idx == b].mean() for b in range(4)]).round(1)


# --------------------------------------------------------------- features
def _welch(X, sfreq, seg_s=2.0):
    """Hann-window Welch PSD over the last axis -> (freqs, psd)."""
    n = X.shape[-1]
    nper = min(n, int(round(seg_s * sfreq)))
    step = nper // 2
    starts = range(0, n - nper + 1, step)
    win = np.hanning(nper)
    segs = np.stack([X[..., s:s + nper] for s in starts], axis=-2)
    segs = segs - segs.mean(-1, keepdims=True)
    spec = np.abs(np.fft.rfft(segs * win, axis=-1)) ** 2
    psd = spec.mean(-2) / (sfreq * (win ** 2).sum())
    return np.fft.rfftfreq(nper, 1.0 / sfreq), psd


def spectral_features(X, sfreq):
    """(N, C, T) EEG -> (N, F) handcrafted sleep features.

    Per channel: log absolute and relative power in 12 bands, sleep ratios,
    spectral edge/entropy/centroid, Hjorth parameters, amplitude statistics.
    Across channels: channel-mean of every per-channel feature, so the
    feature vector length does not depend on the channel count.
    """
    X = np.asarray(X, dtype=np.float64)
    freqs, psd = _welch(X, sfreq)                       # (N, C, F)
    keep = (freqs >= 0.5) & (freqs <= 40)
    f, p = freqs[keep], psd[..., keep] + 1e-12
    total = p.sum(-1)
    bp = np.stack([p[..., (f >= lo) & (f < hi)].sum(-1) for lo, hi in BANDS],
                  axis=-1)                              # (N, C, B)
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
    q = np.percentile(np.abs(xc), [50, 95, 99], axis=-1)   # (3, N, C)

    per_ch = np.concatenate([
        np.log(bp), np.log(rel), np.log(ratios),
        np.stack([np.log(total), sef50, sef90, entropy, centroid,
                  np.log(v0), mobility, complexity, np.log(kurt), skew,
                  line, zcr, p2p], -1),
        np.log(np.moveaxis(q, 0, -1) + 1e-6),
    ], axis=-1)                                         # (N, C, F)
    return per_ch.astype(np.float32)


def flatten_channels(per_ch, mode="concat"):
    """(N, C, F) -> (N, F') : keep channels apart or average them."""
    if mode == "concat":
        return per_ch.reshape(len(per_ch), -1)
    return np.concatenate([per_ch.mean(1), per_ch.std(1)], axis=-1)


# --------------------------------------------------------------- decoding
CLASS_EDGES = np.array([0, 10, 20, 30, 40, 55, 70, 90, 120, 150, 200, 250,
                        300, 360, 420, 480, 540, 599.5, 601.0])


def to_class(y):
    return np.clip(np.digitize(y, CLASS_EDGES[1:-1]), 0,
                   len(CLASS_EDGES) - 2)


def class_values(y_train):
    """Representative latency (median of train targets) per class."""
    c = to_class(y_train)
    return np.array([np.median(y_train[c == k]) for k in range(c.max() + 1)])


def decode(proba, values, bin_weight):
    """Weighted median of the class distribution -> point prediction.

    ``bin_weight[b]`` scales the mass of classes whose value falls in metric
    bin ``b``; choosing ``severity / prior`` minimises the expected (W-)bMAE.
    """
    w = proba * bin_weight[bin_index(values)][None, :]
    order = np.argsort(values)
    v, w = values[order], w[:, order]
    cw = np.cumsum(w, axis=1)
    half = cw[:, -1:] / 2.0
    return v[np.argmax(cw >= half, axis=1)]


def metric_weights(y_train, severity=None):
    """Per-bin multipliers ``severity / prior`` for :func:`decode`."""
    prior = np.bincount(bin_index(y_train), minlength=4) / len(y_train)
    sev = np.ones(4) if severity is None else severity
    return sev / prior


def sample_weights(y, severity=None):
    """Training weights that make each metric bin count equally."""
    idx = bin_index(y)
    counts = np.bincount(idx, minlength=4).astype(float)
    sev = np.ones(4) if severity is None else severity
    w = sev[idx] / counts[idx]
    return w / w.mean()
