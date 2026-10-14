"""Dependency-free copy of the REVE encoder (inference path only).

Re-implements braindecode 1.8.1's ``REVE`` forward pass (El Ouahidi et al.,
NeurIPS 2025; BSD-3 braindecode implementation) in plain PyTorch, with the
same parameter names, so a fine-tuned braindecode state dict loads with
``strict=True``. Channel positions come from REVE's public position bank
(``reve_positions.json``), shipped next to the weights.
"""

import json
import math

import torch
import torch.nn.functional as F
from torch import nn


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
        names = [str(n).removeprefix("EEG ").split("-", 1)[0].strip() for n in ch_names]
        missing = [n for n in names if n not in bank]
        if missing:
            raise ValueError(f"REVE position bank has no entry for {missing}")
        self.default_pos = torch.tensor([bank[n] for n in names], dtype=torch.float32)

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
