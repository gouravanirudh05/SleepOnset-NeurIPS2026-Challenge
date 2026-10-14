"""Track 03 (Sleep Onset), Muse streamed task - ensemble of causal sequence models.

Evaluation streams each recording one 5-s window at a time (B = 1), forward
in time, on a fresh copy of the model whose ``reset_state()`` runs first.
Per recording the model keeps the window count, every GRU's hidden state,
the running sum of the standardized features (for "deviation" inputs) and
the feature history (for the causal transformers).

1. per-window features (``window_features``) from raw microvolts: band
   power, ratios, spectral shape, Hjorth, EMG, for TP9/AF7/AF8/TP10 and the
   bipolar AF7-AF8 (slow eye movements) and TP9-TP10;
2. groups of causal GRUs (several seeds each) over the standardized
   features plus elapsed time and the window's phase in its 30-s scoring
   epoch (first-N2 annotations sit on a 30-s grid from the recording start).
   Class-head groups give a posterior over latency classes; lattice-head
   groups mix "N2 at the m-th epoch boundary ahead" (exact lattice values)
   with a coarse component for off-grid recordings. All groups are mapped
   onto 5-s cells of remaining time (0-1800 s) and averaged;
3. if the first window shows no device-start transient (a trimmed
   recording: those all start 15-25 min before N2), the posterior restricted
   to such lengths is mixed in with weight P(trimmed);
4. the Bayes decision for the per-recording W-bMAE: weighted median of the
   capped class values, each class weighted by its severity divided by the
   number of windows its bin will hold in this recording; classes implying
   an impossible recording length are dropped.

Only the current and past windows of the recording are used. A dead or
missing channel is mapped to the training mean of its features (as the
channel-dropout augmentation did). Artifact: ``muse_ens.pt``.
Imports: numpy, torch.
"""

import copy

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


# --------------------------------------------------------------- models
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


class SleepTF(nn.Module):
    def __init__(self, d_in, hidden=96, emb=96, drop=0.25, layers=2, n_out=21, heads=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(drop), nn.Linear(d_in, emb), nn.GELU(),
                                 nn.LayerNorm(emb))
        self.proj = nn.Linear(emb + n_time(), hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, drop, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden + emb + n_time(), n_out))

    def forward(self, x, k, h=None):
        e = torch.cat([self.inp(x), time_feats(k)], -1)
        L = x.shape[1]
        mask = torch.triu(torch.full((L, L), float("-inf"), device=x.device), 1)
        o = self.enc(self.proj(e), mask=mask, is_causal=True)
        return self.head(torch.cat([o, e], -1)), None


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


def trim_gate(proba, k, q_trim, lo, hi):
    """Recordings whose start was trimmed (no device-start transient in the
    first window) all have 15-25 min before N2: mix in the posterior restricted
    to those lengths, weighted by P(trimmed)."""
    if q_trim <= 0:
        return proba
    Ntot = k + 1 + np.round(CELL_VALUES / WIN_S)
    ok = (Ntot >= lo) & (Ntot <= hi)
    r = proba * ok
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

    def __init__(self, groups, mu, sd, sfreq, order, device, trim=None):
        self.groups, self.mu, self.sd, self.trim = groups, mu, sd, trim
        self.sfreq, self.order, self.device = sfreq, order, device
        self.masks = channel_masks(len(mu))
        self.reset_state()

    def reset_state(self):
        self.k = 0
        self.p_grid = {}
        self.q_trim = 0.0
        self.sum = np.zeros(len(self.mu))
        self.hist, self.khist = [], []
        self.h = [[None] * len(g["nets"]) for g in self.groups]

    def __deepcopy__(self, memo):
        new = copy.copy(self)
        new.sum = self.sum.copy()
        new.p_grid = dict(self.p_grid)
        new.hist, new.khist = list(self.hist), list(self.khist)
        new.h = [[None if h is None else h.clone() for h in hs] for hs in self.h]
        return new

    def _features(self, X):
        X = np.asarray(X.detach().cpu().numpy() if torch.is_tensor(X) else X, np.float64)
        X = X[:, self.order]                                    # TP9, AF7, AF8, TP10
        dead = np.isnan(X).mean(-1) > 0.5
        dead |= np.nan_to_num(X).std(-1) < DEAD_UV
        f = (window_features(X, self.sfreq) - self.mu) / self.sd
        for i, c in zip(*np.nonzero(dead)):
            f[i, self.masks[c]] = 0.0
        return np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)

    def _gate(self, X0):
        """P(on-grid) of this recording from its first window (raw uV)."""
        x = np.asarray(X0.detach().cpu().numpy() if torch.is_tensor(X0) else X0, np.float64)
        x = x[self.order]
        st = start_features(x, self.sfreq)
        dead = (np.isnan(x).mean(-1) > 0.5) | (np.nan_to_num(x).std(-1) < DEAD_UV)
        if self.trim is not None:
            t = self.trim
            st_t = st.copy()
            for c in np.flatnonzero(dead):              # dead channel: neutral (training mean)
                st_t[[c, 4 + c, 8 + c, 12 + c]] = t["mu"][[c, 4 + c, 8 + c, 12 + c]]
            z = ((st_t - t["mu"]) / t["sd"]) @ t["coef"] + t["intercept"][0]
            self.q_trim = float(1.0 - 1.0 / (1.0 + np.exp(-z)))       # P(trimmed start)
        for g in self.groups:
            if g["gate"] is not None:
                z = ((st - g["gate"]["mu"]) / g["gate"]["sd"]) @ g["gate"]["coef"] + g["gate"]["intercept"][0]
                g_p = 1.0 / (1.0 + np.exp(-z))
                self.p_grid[id(g)] = g_p

    @torch.inference_mode()
    def predict(self, X):
        if self.k == 0:
            self._gate(X[0])
        for g in self.groups:
            if g["gate"] is not None:
                g["p_grid"] = self.p_grid[id(g)]
        feats = self._features(X)
        out = []
        for i in range(len(feats)):                             # consecutive windows
            f = feats[i]
            self.sum += f
            dev = np.concatenate([f, f - self.sum / (self.k + 1)])
            self.hist.append(f)
            self.khist.append(self.k)
            p_all = 0.0
            for gi, g in enumerate(self.groups):
                p = np.zeros(N_CELLS)
                for j, net in enumerate(g["nets"]):
                    if g["arch"] == "tf":
                        x = np.stack(self.hist) if not g["dev"] else None
                        if g["dev"]:
                            cs = np.cumsum(self.hist, 0) / np.arange(1, len(self.hist) + 1)[:, None]
                            x = np.concatenate([np.stack(self.hist), np.stack(self.hist) - cs], 1)
                        xt = torch.as_tensor(x[None], dtype=torch.float32, device=self.device)
                        kt = torch.as_tensor(np.array(self.khist)[None], device=self.device)
                        logits, _ = net(xt, kt)
                        logits = logits[0, -1]
                    else:
                        v = dev if g["dev"] else f
                        xt = torch.as_tensor(v[None, None], dtype=torch.float32, device=self.device)
                        kt = torch.full((1, 1), self.k, dtype=torch.long, device=self.device)
                        logits, self.h[gi][j] = net(xt, kt, self.h[gi][j])
                        logits = logits[0, 0]
                    z = logits.float().cpu().numpy()
                    if g["head"] in ("lattice", "gated"):
                        p = p + lattice_proba(z, self.k, g["S"], g["p_grid"] if g["head"] == "gated"
                                              else None)
                    else:
                        q = np.exp(z - z.max())[:g["K"]]        # drop an "already in N2" class
                        p = p + (q / q.sum()) @ g["S"]
                p_all = p_all + p / len(g["nets"])
            p_all = p_all / len(self.groups)
            if self.trim is not None:
                p_all = trim_gate(p_all, self.k, self.q_trim, self.trim["lo"], self.trim["hi"])
            out.append(decode(p_all, self.k, CELL_VALUES))
            self.k += 1
        return np.clip(np.array(out, dtype=np.float32), 0.0, 600.0)


class Solver(CompetSolver):

    name = "Muse-LatticeEnsemble-Stream"

    def load_model(self, meta):
        ck = torch.load(meta["submission_dir"] / "muse_ens.pt", map_location="cpu",
                        weights_only=True)
        names = [str(n).strip() for n in meta["ch_names"]]
        order = [names.index(c) if c in names else i for i, c in enumerate(MUSE_CHANNELS)]
        global PHASE
        PHASE = bool(ck.get("phase", False))
        d = int(ck["d_in"])
        groups = []
        for g in ck["groups"]:
            cfg = g["cfg"]
            arch = cfg.get("arch", "gru")
            dev = bool(cfg.get("dev", False))
            edges = g["edges"].numpy().astype(np.float64)
            K = len(edges) - 1
            head = cfg.get("head", "class")
            n_out = (1 + M_LAT + K if head in ("lattice", "gated")
                     else K + (1 if cfg.get("post") == "extra" else 0))
            cls = SleepTF if arch == "tf" else SleepGRU
            nets = []
            for sd in g["members"]:
                net = cls(2 * d if dev else d, int(cfg.get("hidden", 96)), int(cfg.get("emb", 64)),
                          float(cfg.get("drop", 0.25)),
                          int(cfg.get("layers", 2 if arch == "tf" else 1)), n_out)
                net.load_state_dict(sd, strict=True)
                nets.append(net.to(meta["device"]).eval())
            gate = None
            if head == "gated":
                gate = {k_: v.numpy().astype(np.float64) for k_, v in g["gate"].items()}
            groups.append({"arch": arch, "dev": dev, "nets": nets, "head": head, "K": K,
                           "S": spread_matrix(edges), "gate": gate, "p_grid": None})
        trim = None
        if "trim" in ck:
            trim = {k_: v.numpy().astype(np.float64) for k_, v in ck["trim"].items()}
        return StreamModel(groups, ck["mu"].numpy(), ck["sd"].numpy(),
                           float(meta["sfreq"]), order, meta["device"], trim)
