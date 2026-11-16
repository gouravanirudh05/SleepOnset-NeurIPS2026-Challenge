"""Stacked per-window networks for the Muse submission, in plain PyTorch.

Re-implementations of REVE-base (El Ouahidi et al., NeurIPS 2025) and
CBraMod (Wang et al., ICLR 2025) with braindecode 1.8.1's parameter names, so
the Kaggle-trained state dicts (LoRA merged) load strictly; the per-window
classifier ``REVEWin`` and the context model ``CtxNet`` (window encoder + a
causal GRU over the last L window embeddings).
"""

import copy
import json
import math
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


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
