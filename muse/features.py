"""Per-window EEG features for the Muse sleep-onset task (numpy only).

The same function runs in training (all windows at once) and inside the
streamed ``submission.py`` (one window per call), so features match exactly.

Input: ``(N, 4, T)`` windows in microvolts (TP9, AF7, AF8, TP10), any
sampling rate. Two bipolar derivations are added: AF7-AF8 (horizontal eye
movements, e.g. slow eye movements of drowsiness) and TP9-TP10. For each of
the 6 signals: log absolute and relative power in 10 bands, sleep ratios,
spectral edge / entropy / centroid, Hjorth parameters, amplitude statistics
and high-frequency (EMG) power.
"""

import numpy as np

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
