"""Shared pieces for the Muse streamed sleep-onset models.

- data loading (``export_muse.py`` arrays) and cached per-window features;
- recording structure: window index k, total windows N, uncapped remaining
  time r (only for training targets: the model never sees N or r);
- the official metric (per-recording W-bMAE, averaged over recordings);
- the decision rule: weighted median of the posterior over remaining time,
  each class weighted by its exact per-recording metric weight at window k;
- causal context features (EMAs, deviations from the recording's own
  running baseline, elapsed time) for tree models.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OFFICIAL = HERE.parents[1] / "2026-competition-latest/tracks/sleep_onset"
ARR = HERE.parents[1] / "data/muse_arrays"
WIN_S = 5.0
SEV = np.array([10.0, 5.0, 3.0, 1.0])
BIN_EDGES = np.array([0.0, 40.0, 90.0, 300.0, 600.0])
# classes over UNCAPPED remaining time (s); errors use min(value, 600)
import os
EDGES = np.array([0, 10, 20, 30, 40, 55, 70, 90, 120, 160, 200, 250, 300, 375, 450, 525,
                  600, 750, 900, 1100, 1350, 1801.0])
# "fine": 5-s classes up to 2 min. Most first-N2 annotations sit on a 30-s grid
# from the recording start, so near onset the remaining time takes lattice
# values; 5-s classes let the model put its mass on them.
EDGES_FINE = np.r_[np.arange(0, 121, 5), [140, 160, 180, 200, 225, 250, 275, 300, 350, 400,
                                          450, 500, 550, 600, 700, 800, 900, 1050, 1200, 1400,
                                          1801]].astype(float)
if os.environ.get("SLEEP_CLASSES") == "fine":
    EDGES = EDGES_FINE
K = len(EDGES) - 1


def load(split):
    d = np.load(ARR / f"{split}.npz")
    return {k: d[k] for k in d.files}


def meta():
    return json.loads((ARR / "meta.json").read_text())


def structure(d):
    """Per-window recording index, position k, total N and uncapped remaining r."""
    n = d["rec_n"]
    rec = np.repeat(np.arange(len(n)), n)
    k = np.concatenate([np.arange(m) for m in n])
    N = np.repeat(n, n)
    y = d["y"].astype(np.float64)
    last = np.cumsum(n) - 1
    r = y[last][rec] + WIN_S * (N - 1 - k)          # exact: windows are contiguous
    assert np.allclose(np.minimum(r, 600.0), y, atol=1e-3)
    return rec, k, N, r


def windows(d, sfreq, T):
    """(N_windows, C, T) view of the continuous signals."""
    out = []
    for o, m in zip(d["rec_off"], d["rec_n"]):
        x = d["sig"][:, o:o + m * T]
        out.append(x.reshape(x.shape[0], m, T).transpose(1, 0, 2))
    return np.concatenate(out)


def features(split, force=False, version="v1"):
    """Cached per-window features (N_windows, D)."""
    from features import window_features, window_features_v2
    from features import window_features_v3
    if version == "v1r":                         # v1 + rolling 30-s features
        return np.concatenate([features(split), roll30(split, force)], 1)
    fn = {"v1": window_features, "v2": window_features_v2, "v3": window_features_v3}[version]
    f = ARR / (f"feat_{split}.npy" if version == "v1" else f"feat{version}_{split}.npy")
    if f.exists() and not force:
        return np.load(f)
    d, m = load(split), meta()
    X = windows(d, float(m["sfreq"]), int(m["n_times"]))
    F = np.concatenate([fn(X[i:i + 4096], float(m["sfreq"]))
                        for i in range(0, len(X), 4096)])
    np.save(f, F)
    return F


def roll30(split, force=False):
    """Cached rolling-30-s features of every window (current + up to 5 previous windows)."""
    from features import ROLL_WINDOWS, rolling_features
    f = ARR / f"featroll_{split}.npy"
    if f.exists() and not force:
        return np.load(f)
    d, m = load(split), meta()
    T, fs = int(m["n_times"]), float(m["sfreq"])
    out = []
    for o, n in zip(d["rec_off"], d["rec_n"]):
        x = d["sig"][:, o:o + n * T]
        rows = [None] * n
        for L in range(1, ROLL_WINDOWS + 1):          # group windows by context length
            ks = [k for k in range(n) if min(k + 1, ROLL_WINDOWS) == L]
            if ks:
                seg = np.stack([x[:, (k + 1 - L) * T:(k + 1) * T] for k in ks])
                for k, v in zip(ks, rolling_features(seg, fs)):
                    rows[k] = v
        out.append(np.stack(rows))
    F = np.concatenate(out)
    np.save(f, F)
    return F


# ------------------------------------------------------------------ metric
def bin_of(y):
    return np.clip(np.digitize(y, BIN_EDGES[1:-1]), 0, 3)


def wbmae_rec(y, p):
    """Per-recording W-bMAE (official definition: non-empty bins only)."""
    b, e = bin_of(y), np.abs(p - y)
    nb = [i for i in range(4) if np.any(b == i)]
    return float(sum(SEV[i] * e[b == i].mean() for i in nb) / SEV[nb].sum())


def score(y, pred, rec):
    """Mean per-recording W-bMAE, plus bMAE over all windows."""
    per = np.array([wbmae_rec(y[rec == r], pred[rec == r]) for r in np.unique(rec)])
    b, e = bin_of(y), np.abs(pred - y)
    bmae = np.mean([e[b == i].mean() for i in range(4) if np.any(b == i)])
    return float(per.mean()), float(bmae), per


# ----------------------------------------------------------------- decoding
def class_of(r):
    return np.clip(np.digitize(r, EDGES[1:-1]), 0, K - 1)


def class_values(r_train):
    c = class_of(r_train)
    return np.array([np.median(r_train[c == j]) if np.any(c == j)
                     else (EDGES[j] + EDGES[j + 1]) / 2 for j in range(K)])


def bin_counts(Ntot):
    """Windows per metric bin of a recording with Ntot windows (array)."""
    Ntot = np.asarray(Ntot, float)
    return np.stack([np.minimum(Ntot, 8), np.clip(Ntot - 8, 0, 10),
                     np.clip(Ntot - 18, 0, 42), np.maximum(Ntot - 60, 0)], -1)


def window_weight(y, N):
    """Metric weight of each window given its capped target y and its
    recording's window count N: SEV_b / (n_b * sum of SEV over non-empty bins)."""
    b = bin_of(y)
    cnt = bin_counts(N)
    Z = (SEV[None, :] * (cnt > 0)).sum(-1)
    return SEV[b] / np.maximum(cnt[np.arange(len(y)), b], 1) / Z


N_CELLS = 360                     # 5-s cells of remaining time, 0-1800 s
CELL_VALUES = 5.0 * np.arange(N_CELLS)


def decode(proba, k, values, far_scale=1.0, power=1.0, support=(12, 360), chunk=4000):
    if len(k) > chunk:                             # bound memory for fine grids
        return np.concatenate([decode(proba[i:i + chunk], k[i:i + chunk], values, far_scale,
                                      power, support) for i in range(0, len(k), chunk)])
    return _decode(proba, k, values, far_scale, power, support)


def _decode(proba, k, values, far_scale=1.0, power=1.0, support=(12, 360)):
    """Bayes decision for the per-recording W-bMAE.

    proba (n, K) posterior over uncapped remaining time; k (n,) window index.
    Each class j implies a total length N = k + 1 + values_j / 5 and a capped
    target min(values_j, 600) in metric bin b; its weight is
    SEV_b / (#windows of bin b in that recording * sum of SEV over non-empty bins).
    """
    vc = np.minimum(values, 600.0)
    b = bin_of(vc)
    Ntot = (k[:, None] + 1 + np.round(values[None, :] / WIN_S))       # (n, K)
    cnt = bin_counts(Ntot)                                              # (n, K, 4)
    Z = (SEV[None, None, :] * (cnt > 0)).sum(-1)                        # (n, K)
    nb = np.take_along_axis(cnt, b[None, :, None].repeat(len(k), 0), -1)[..., 0]
    w = (SEV[b][None, :] / np.maximum(nb, 1) / Z) ** power
    w = w * np.where(b == 3, far_scale, 1.0)[None, :]
    if support is not None:                        # drop impossible recording lengths
        ok = (Ntot >= support[0]) & (Ntot <= support[1])
        proba = np.where((proba * ok).sum(1, keepdims=True) > 0, proba * ok, proba)
    w = proba * w
    order = np.argsort(vc, kind="stable")
    cw = np.cumsum(w[:, order], 1)
    return vc[order][np.argmax(cw >= cw[:, -1:] / 2, 1)]


# --------------------------------------------------------- context features
def ema(F, rec, half_life):
    """Causal exponential moving average within each recording."""
    a = 0.5 ** (1.0 / half_life)
    out = np.empty_like(F)
    for r in np.unique(rec):
        idx = np.flatnonzero(rec == r)
        acc = F[idx[0]].copy()
        for j, i in enumerate(idx):
            acc = F[i] if j == 0 else a * acc + (1 - a) * F[i]
            out[i] = acc
    return out


def cummean(F, rec):
    out = np.empty_like(F)
    for r in np.unique(rec):
        idx = np.flatnonzero(rec == r)
        out[idx] = np.cumsum(F[idx], 0) / np.arange(1, len(idx) + 1)[:, None]
    return out
