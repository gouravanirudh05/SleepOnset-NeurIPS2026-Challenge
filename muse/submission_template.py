"""Track 03 (Sleep Onset), Muse streamed task - causal GRU over EEG features.

Evaluation streams each recording one 5-s window at a time (B = 1), forward
in time, on a fresh copy of the model whose ``reset_state()`` runs first.
This model keeps, per recording, the hidden state of each ensemble member
and the window count:

1. per-window features (``window_features``): log absolute/relative band
   power, sleep ratios, spectral shape, Hjorth and EMG indicators of the four
   Muse channels and two bipolar derivations (AF7-AF8 for slow eye movements,
   TP9-TP10), from raw microvolts;
2. an ensemble of causal GRUs (seed soup of predictions) over the
   standardized features plus elapsed time -> posterior over the remaining
   time to the first N2 epoch (uncapped classes up to 30 min);
3. the Bayes decision for the per-recording W-bMAE: weighted median of the
   capped class values, each class weighted by its severity divided by the
   number of windows its metric bin will hold in this recording.

Only the current and past windows of the recording are used. Artifacts:
``muse_gru.pt`` (weights, feature normalisation, class values).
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
# Recording lengths (windows) the posterior may imply; training spans 18-300.
N_MIN, N_MAX = 12, 360
DEAD_UV = 0.1            # a channel with std below this (uV) in a window is dead
BIN_EDGES = np.array([0.0, 40.0, 90.0, 300.0, 600.0])
WIN_S = 5.0

# ------------------------------------------------------------ features
# <<FEATURES>>


# --------------------------------------------------------------- model
class SleepGRU(nn.Module):
    def __init__(self, d_in, n_classes, hidden=96, emb=64, drop=0.25):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(drop), nn.Linear(d_in, emb), nn.GELU(),
                                 nn.LayerNorm(emb))
        self.gru = nn.GRU(emb + 2, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden + emb + 2, n_classes))

    @staticmethod
    def time_feats(k):
        k = k.float()
        return torch.stack([k / 100.0, torch.log1p(k) / 5.0], -1)

    def forward(self, x, k, h=None):
        e = torch.cat([self.inp(x), self.time_feats(k)], -1)
        o, h = self.gru(e, h)
        return self.head(torch.cat([o, e], -1)), h


def decode(proba, k, values):
    """Weighted median for the per-recording W-bMAE at window index k.

    Classes implying an impossible recording length (outside N_MIN..N_MAX
    windows) are dropped first: tiny posterior tails on them would otherwise
    carry the large near-onset weights."""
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
    """Stateful per-recording predictor (deepcopy-safe plain attributes)."""

    def __init__(self, nets, mu, sd, values, sfreq, order, device):
        self.nets, self.mu, self.sd, self.values = nets, mu, sd, values
        self.sfreq, self.order, self.device = sfreq, order, device
        self.masks = channel_masks(len(mu))
        self.reset_state()

    def reset_state(self):
        self.h = [None] * len(self.nets)
        self.k = 0

    def __deepcopy__(self, memo):
        new = copy.copy(self)
        new.h = [None if h is None else h.clone() for h in self.h]
        return new                       # networks are read-only: shared

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X.detach().cpu().numpy() if torch.is_tensor(X) else X, np.float64)
        X = X[:, self.order]                                    # TP9, AF7, AF8, TP10
        # dead / missing channels: their features are set to the training mean,
        # as the channel-dropout augmentation did during training
        dead = np.isnan(X).mean(-1) > 0.5
        dead |= np.nan_to_num(X).std(-1) < DEAD_UV
        feats = (window_features(X, self.sfreq) - self.mu) / self.sd
        for i, c in zip(*np.nonzero(dead)):
            feats[i, self.masks[c]] = 0.0
        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        out = []
        for i in range(len(X)):                                 # consecutive windows
            x = torch.as_tensor(feats[i:i + 1, None], dtype=torch.float32, device=self.device)
            k = torch.full((1, 1), self.k, dtype=torch.long, device=self.device)
            p = 0.0
            for j, net in enumerate(self.nets):
                logits, self.h[j] = net(x, k, self.h[j])
                p = p + F.softmax(logits[0, 0].float(), -1).cpu().numpy()
            out.append(decode(p / len(self.nets), self.k, self.values))
            self.k += 1
        return np.clip(np.array(out, dtype=np.float32), 0.0, 600.0)


class Solver(CompetSolver):

    name = "Muse-GRU-Stream"

    def load_model(self, meta):
        ck = torch.load(meta["submission_dir"] / "muse_gru.pt", map_location="cpu",
                        weights_only=True)
        names = [str(n).strip() for n in meta["ch_names"]]
        order = [names.index(c) if c in names else i for i, c in enumerate(MUSE_CHANNELS)]
        nets = []
        for sd in ck["members"]:
            net = SleepGRU(int(ck["d_in"]), int(ck["n_classes"]),
                           int(ck["hidden"]), int(ck["emb"]))
            net.load_state_dict(sd, strict=True)
            nets.append(net.to(meta["device"]).eval())
        return StreamModel(nets, ck["mu"].numpy(), ck["sd"].numpy(),
                           ck["values"].numpy().astype(np.float64),
                           float(meta["sfreq"]), order, meta["device"])
