"""Track 03 (Sleep Onset) — frozen REVE encoder + linear ridge head.

Self-contained inference code, per the Submission Guide: the encoder, the
pooling and the head all live in this file. The only shipped artifact is
``head.npz`` (StandardScaler mean/scale + Ridge coef/intercept as plain numpy
arrays, so loading does not depend on the worker's scikit-learn version).
REVE's pretrained weights (``brain-bzh/reve-base``) and its electrode position
bank are pre-staged on the Codabench workers; nothing is downloaded or written
during evaluation.

``predict(X)`` takes ``(B, C, T)`` on ``meta["device"]`` and returns ``(B,)``
float latencies in seconds, clipped to the task's [0, 600] range.
"""

import numpy as np
import torch
import torch.nn.functional as F

from benchmark_utils.base_solver import CompetSolver

MAX_LATENCY = 600.0


class REVEEncoder:
    """Frozen pretrained braindecode REVE (200 Hz) -> pooled ``(B, D)``."""

    REVE_SFREQ = 200
    PATCH_SIZE = 200

    def __init__(self, meta):
        from braindecode.models import REVE

        self.sfreq = float(meta["sfreq"])
        self.device = meta["device"]
        self.n_times = max(
            round(meta["n_times"] * self.REVE_SFREQ / self.sfreq), 1
        )
        if self.n_times < self.PATCH_SIZE:
            raise ValueError(
                "REVE needs at least one second of EEG after resampling "
                f"to 200 Hz; this window has {self.n_times} samples"
            )
        self.model = REVE.from_pretrained(
            "brain-bzh/reve-base",
            n_outputs=1,
            n_chans=meta["n_chans"],
            n_times=self.n_times,
            sfreq=self.REVE_SFREQ,
            chs_info=None,
        ).to(self.device)
        self._set_channel_positions(meta.get("ch_names"))
        self.model.eval()
        self.model.requires_grad_(False)

    def _set_channel_positions(self, ch_names):
        if not ch_names or len(ch_names) != self.model.n_chans:
            raise ValueError(
                "REVE needs one standard EEG channel name per input channel"
            )
        # Bipolar names such as "EEG Fpz-Cz" map to their active electrode.
        names = [str(name).removeprefix("EEG ").split("-", 1)[0]
                 for name in ch_names]
        known = self.model._position_bank.mapping
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError(
                "REVE cannot locate these EEG channels: " + ", ".join(unknown)
            )
        self.model.default_pos = self.model.get_positions(names)

    @torch.inference_mode()
    def encode(self, X):
        X = torch.as_tensor(X, dtype=torch.float32).to(self.device)
        if X.shape[-1] != self.n_times:
            X = F.interpolate(
                X, size=self.n_times, mode="linear", align_corners=False
            )
        mean = X.mean(dim=-1, keepdim=True)
        std = X.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        X = ((X - mean) / std).clamp(-15.0, 15.0)
        out = self.model(X, return_features=True)
        feats = out["features"] if isinstance(out, dict) else out
        if feats.ndim == 4:      # (B, C, T', D) -> mean over channels
            feats = feats.mean(dim=1)
        elif feats.ndim == 2:    # (B, D) -> singleton time axis
            feats = feats[:, None, :]
        # Mean-pool over time; the head runs in float64 on CPU.
        return feats.mean(dim=1).double().cpu().numpy()   # (B, D)


class REVERegressor:
    """REVE features -> standardize -> ridge, in seconds."""

    def __init__(self, encoder, head):
        self.encoder = encoder
        self.mean = head["mean"]
        self.scale = head["scale"]
        self.coef = head["coef"]
        self.intercept = float(head["intercept"])

    def predict(self, X):
        feats = self.encoder.encode(X)                     # (B, D)
        pred = ((feats - self.mean) / self.scale) @ self.coef + self.intercept
        return np.clip(pred, 0.0, MAX_LATENCY).astype(np.float32)  # (B,)


class Solver(CompetSolver):

    name = "REVE-Sleep"

    def load_model(self, meta):
        with np.load(meta["submission_dir"] / "head.npz") as head:
            head = {key: head[key] for key in head.files}
        return REVERegressor(REVEEncoder(meta), head)
