#!/usr/bin/env python3
import os
import math
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, recall_score, precision_score, roc_curve

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from tqdm import tqdm
import timm

import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
ROOT = "filterbanks_bn"
IN_SHAPE = (1, 150, 1684)

LATENT_DIM = 128

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.backends.cudnn.benchmark = True

# ============================================================
# DATA
# ============================================================
class SpecDataset(Dataset):
    def __init__(self, files):
        self.files = list(files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        x = torch.load(self.files[idx], map_location="cpu").float()
        if x.dim() == 2:
            x = x.unsqueeze(0)
        return x



# ============================================================
# ENCODER
# ============================================================
class SwinSmallGlobalEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre = nn.Conv2d(1, 1, kernel_size=3, stride=(2, 4), padding=1)
        self.backbone = timm.create_model(
            "swin_small_patch4_window7_224",
            img_size=(75, 421),
            in_chans=1,
            num_classes=0,
            global_pool="avg",
            pretrained=True,
            drop_path_rate=0.1,
        )
        self.embed_dim = self.backbone.num_features

    def forward(self, x):
        x = self.pre(x)
        return self.backbone(x)

# ============================================================
# HYENA
# ============================================================
class HyenaFilter(nn.Module):
    def __init__(self, dim, kernel_size, order=2, hidden_size=64, num_pos_feats=6, decay=3.0):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.order = order

        self.pos_mlp = nn.Sequential(
            nn.Linear(num_pos_feats, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
        )
        self.out_proj = nn.Linear(hidden_size, order * dim)

        t = torch.linspace(0, 1, steps=kernel_size).unsqueeze(-1)
        self.register_buffer("t", t, persistent=False)
        self.decay = decay
        self.num_pos_feats = num_pos_feats

    def _pos_enc(self):
        t = self.t
        feats = [
            t, t**2,
            torch.sin(2 * math.pi * t), torch.cos(2 * math.pi * t),
            torch.sin(4 * math.pi * t), torch.cos(4 * math.pi * t),
        ]
        x = torch.cat(feats, dim=-1)
        if x.size(-1) > self.num_pos_feats:
            x = x[..., : self.num_pos_feats]
        elif x.size(-1) < self.num_pos_feats:
            x = F.pad(x, (0, self.num_pos_feats - x.size(-1)))
        return x

    def _envelope(self):
        t = self.t.squeeze(-1)
        return torch.exp(-self.decay * t)

    def forward(self):
        pos = self._pos_enc()
        h = self.pos_mlp(pos)
        h = self.out_proj(h)
        h = h.view(self.kernel_size, self.order, self.dim)
        h = h.permute(1, 2, 0).contiguous()
        return h * self._envelope().view(1, 1, self.kernel_size)

class HyenaBlock(nn.Module):
    def __init__(self, dim, kernel_size=128, order=2, filter_hidden=64):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim * (order + 1))
        self.filter = HyenaFilter(dim, kernel_size, order, filter_hidden)
        self.out_proj = nn.Linear(dim, dim)
        self.order = order

    def _fft_conv(self, u, k):
        B, D, L = u.shape
        K = k.shape[-1]
        fft_size = 2 ** (L + K - 1).bit_length()
        u_fft = torch.fft.rfft(u, n=fft_size)
        k_fft = torch.fft.rfft(F.pad(k, (0, fft_size - K)), n=fft_size)
        y = torch.fft.irfft(u_fft * k_fft.unsqueeze(0), n=fft_size)[..., :L]
        return y.permute(0, 2, 1).contiguous()

    def forward(self, x):
        B, L, D = x.shape
        r = x
        x = self.norm(x)
        u = self.in_proj(x).view(B, L, self.order + 1, D)
        z = u[:, :, 0, :]
        gates = u[:, :, 1:, :]
        zt = z.permute(0, 2, 1).contiguous()
        h = self.filter()
        for i in range(self.order):
            z = torch.tanh(gates[:, :, i, :]) * self._fft_conv(zt, h[i])
            zt = z.permute(0, 2, 1).contiguous()
        return r + self.out_proj(z)

class HyenaDecoder(nn.Module):
    def __init__(self, latent_dim, hy_layers=4, out_shape=IN_SHAPE):
        super().__init__()
        assert hy_layers >= 1

        self.out_shape = out_shape
        self.H0, self.W0 = 10, 106
        self.base_ch = 96
        self.hy_layers = hy_layers

        self.fc = nn.Linear(latent_dim, self.base_ch * self.H0 * self.W0)

        # channel + height progression
        chs = [self.base_ch // (2 ** i) for i in range(hy_layers)]
        Hs  = [self.H0 * (2 ** i) for i in range(hy_layers)]

        self.hy_blocks = nn.ModuleList([
            HyenaBlock(chs[i] * Hs[i])
            for i in range(hy_layers)
        ])

        self.convs = nn.ModuleList([
            nn.Conv2d(chs[i], chs[i + 1], 1)
            for i in range(hy_layers - 1)
        ])

        self.head = nn.Sequential(
            nn.Conv2d(chs[-1], 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, out_shape[0], 1),
        )

    def _hy(self, x, h):
        B, C, H, W = x.shape
        x = x.view(B, C * H, W).permute(0, 2, 1)
        x = h(x)
        return x.permute(0, 2, 1).view(B, C, H, W)

    def forward(self, z):
        B = z.size(0)
        x = self.fc(z).view(B, self.base_ch, self.H0, self.W0)

        for i in range(self.hy_layers):
            x = self._hy(x, self.hy_blocks[i])

            if i < self.hy_layers - 1:
                x = F.interpolate(x, scale_factor=2, mode="nearest")
                x = self.convs[i](x)

        x = F.interpolate(
            x,
            size=(self.out_shape[1], self.out_shape[2]),
            mode="nearest",
        )
        return self.head(x)

# ============================================================
# VAE
# ============================================================
class VariationalAutoEncoder(nn.Module):
    def __init__(self, hy_layers=4):
        super().__init__()
        self.E = SwinSmallGlobalEncoder()
        self.mu = nn.Linear(self.E.embed_dim, LATENT_DIM)
        self.log_var = nn.Linear(self.E.embed_dim, LATENT_DIM)
        self.G = HyenaDecoder(LATENT_DIM, hy_layers)
    
    def reparam(self, mu, log_var, tau=1.0):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std * tau

    def _encode(self, x):
        enc = self.E(x)
        mu = self.mu(enc)
        lv = self.log_var(enc)
        return mu, lv

    def encode(self, x):
        mu, lv = self._encode(x)
        z = self.reparam(mu,lv)
        return z

    def forward(self, x, tau=1.0):
        mu, lv = self._encode(x)
        z = self.reparam(mu, lv, tau)
        x_r = self.G(z)
        return x_r, mu, lv
        
if __name__ == "__main__":
    print("This should not be run")

