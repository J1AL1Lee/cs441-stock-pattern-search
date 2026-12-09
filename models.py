# -*- coding: utf-8 -*-
"""Encoders that map a (2, 64) window to an L2-normalised embedding."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import RES


class CNNEncoder(nn.Module):
    """4 conv blocks (k=5) with downsampling, then a positional MLP head.
    Flatten (not global pooling) keeps *where* a peak/trough happens."""

    def __init__(self, dim=64, in_ch=2, width=64):
        super().__init__()
        c = [in_ch, width // 2, width, 2 * width, 2 * width]
        layers = []
        for i in range(4):
            layers += [nn.Conv1d(c[i], c[i + 1], 5, stride=1 if i == 0 else 2, padding=2),
                       nn.BatchNorm1d(c[i + 1]), nn.ReLU(inplace=True)]
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c[-1] * (RES // 8), 256),
                                  nn.ReLU(inplace=True), nn.Linear(256, dim))

    def forward(self, x):
        return F.normalize(self.head(self.conv(x)), dim=1)


class MLPEncoder(nn.Module):
    def __init__(self, dim=64, in_ch=2):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(in_ch * RES, 512), nn.ReLU(inplace=True),
                                 nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Linear(256, dim))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


def build(arch, dim, in_ch=2):
    return (CNNEncoder if arch == "cnn" else MLPEncoder)(dim=dim, in_ch=in_ch)


def info_nce(z1, z2, tau=0.1):
    """Symmetric NT-Xent: matching rows of z1/z2 are positives, rest of batch negatives."""
    z = torch.cat([z1, z2], 0)
    sim = z @ z.t() / tau
    n = z1.shape[0]
    sim.fill_diagonal_(-1e9)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)
