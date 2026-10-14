"""Track 03 (Sleep Onset), Muse streamed task - ensemble of causal sequence models.

Evaluation streams each recording one 5-s window at a time (B = 1), forward
in time, on a fresh copy of the model whose ``reset_state()`` runs first.
Per recording the model keeps the window count, every GRU's hidden state,
the running sum of the standardized features (for "deviation" inputs) and
the feature history (for the causal transformers).

1. per-window features (``window_features``) from raw microvolts: band
   power, ratios, spectral shape, Hjorth, EMG, for TP9/AF7/AF8/TP10 and the
   bipolar AF7-AF8 (slow eye movements) and TP9-TP10;
2. groups of causal models (GRUs and causal transformers, several seeds
   each) over the standardized features plus elapsed time, each giving a
   posterior over the remaining time to the first N2 epoch; groups are
   averaged;
3. the Bayes decision for the per-recording W-bMAE: weighted median of the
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

    def __init__(self, groups, mu, sd, values, sfreq, order, device):
        self.groups, self.mu, self.sd, self.values = groups, mu, sd, values
        self.sfreq, self.order, self.device = sfreq, order, device
        self.masks = channel_masks(len(mu))
        self.n_cls = len(values)
        self.reset_state()

    def reset_state(self):
        self.k = 0
        self.sum = np.zeros(len(self.mu))
        self.hist, self.khist = [], []
        self.h = [[None] * len(g["nets"]) for g in self.groups]

    def __deepcopy__(self, memo):
        new = copy.copy(self)
        new.sum = self.sum.copy()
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

    @torch.inference_mode()
    def predict(self, X):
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
                p = 0.0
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
                    q = F.softmax(logits.float(), -1).cpu().numpy()[:self.n_cls]
                    p = p + q / q.sum()                         # drop an "already in N2" class
                p_all = p_all + p / len(g["nets"])
            out.append(decode(p_all / len(self.groups), self.k, self.values))
            self.k += 1
        return np.clip(np.array(out, dtype=np.float32), 0.0, 600.0)


class Solver(CompetSolver):

    name = "Muse-SeqEnsemble-Stream"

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
            n_out = int(ck["n_classes"]) + (1 if cfg.get("post") == "extra" else 0)
            cls = SleepTF if arch == "tf" else SleepGRU
            nets = []
            for sd in g["members"]:
                net = cls(2 * d if dev else d, int(cfg.get("hidden", 96)), int(cfg.get("emb", 64)),
                          float(cfg.get("drop", 0.25)),
                          int(cfg.get("layers", 2 if arch == "tf" else 1)), n_out)
                net.load_state_dict(sd, strict=True)
                nets.append(net.to(meta["device"]).eval())
            groups.append({"arch": arch, "dev": dev, "nets": nets})
        return StreamModel(groups, ck["mu"].numpy(), ck["sd"].numpy(),
                           ck["values"].numpy().astype(np.float64),
                           float(meta["sfreq"]), order, meta["device"])
