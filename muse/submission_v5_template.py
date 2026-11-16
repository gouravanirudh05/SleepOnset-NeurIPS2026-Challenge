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
DEAD_UV = 0.1                # channel std below this (uV) in a window = dead
N_CELLS = 360                # 5-s cells of remaining time, 0-1800 s
CELL_VALUES = 5.0 * np.arange(N_CELLS)
M_LAT = 61                   # lattice points (epoch boundaries ahead)

# ------------------------------------------------------------ features
# <<FEATURES>>



# ------------------------------------------------------------ stacked networks
# <<STACK>>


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
        self.k = 0
        self.q_trim = 0.0
        self.sums = [np.zeros(len(g["mu"])) for g in self.groups]
        self.esum = [np.zeros(len(g["mu"])) for g in self.groups]      # current 30-s epoch (from the start)
        self.prev = [np.zeros(len(g["mu"])) for g in self.groups]      # previous complete epoch mean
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
                if self.k % 6 == 0:                              # a new scoring epoch starts
                    if self.k > 0:
                        self.prev[gi] = self.esum[gi] / 6.0
                    self.esum[gi] = np.zeros_like(v)
                self.esum[gi] += v
                if g["dev"]:                                     # deviations from causal references
                    cum = self.sums[gi] / (self.k + 1)
                    ref = {"cum": cum, "ep": self.esum[gi] / (self.k % 6 + 1),
                           "pep": self.prev[gi] if self.k >= 6 else cum}
                    v = np.concatenate([v] + [v - ref[m] for m in g["dev"]])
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
        trim = {k_: v.numpy().astype(np.float64) for k_, v in ck["trim"].items()} if "trim" in ck else None
        return StreamModel(groups, stack, float(meta["sfreq"]), order, dev_, trim)
