"""Conditional DCGAN for synthetic thermal-frame generation (64 x 64).

Why a generator in a monitoring project?
  * Faults are rare. A data centre may go months without a real hotspot, so a
    detector never sees enough positives. A conditional generator can produce
    unlimited "hotspot" / "person" / "both" frames on demand.
  * Scenario testing: generate frames for a condition and check that the
    detector raises the right alert (see benchmark.py, "GAN condition check").
  * Privacy: synthetic people in thermal images carry no identity.

Condition is a one-hot vector over config.GAN_CONDITIONS:
  0 normal | 1 hotspot | 2 person | 3 hotspot+person
"""
from __future__ import annotations

import torch
import torch.nn as nn

from . import config as C

N_COND = len(C.GAN_CONDITIONS)
NZ = 64


class Generator(nn.Module):
    def __init__(self, nz=NZ, n_cond=N_COND, ngf=48, emb=16):
        super().__init__()
        self.nz = nz
        self.emb = nn.Linear(n_cond, emb, bias=False)       # one-hot -> embedding

        def up(cin, cout):
            return [nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True)]
        self.net = nn.Sequential(
            nn.ConvTranspose2d(nz + emb, ngf * 8, 4, 1, 0, bias=False), nn.BatchNorm2d(ngf * 8), nn.ReLU(True),  # 4
            *up(ngf * 8, ngf * 4),                                        # 8
            *up(ngf * 4, ngf * 2),                                        # 16
            *up(ngf * 2, ngf),                                            # 32
            nn.ConvTranspose2d(ngf, 1, 4, 2, 1), nn.Tanh())               # 64

    def forward(self, z, cond_onehot):
        h = torch.cat([z, self.emb(cond_onehot)], 1)[:, :, None, None]
        return self.net(h)


class Discriminator(nn.Module):
    """DCGAN critic; the condition is given as 4 constant extra input channels."""

    def __init__(self, n_cond=N_COND, ndf=32):
        super().__init__()

        def down(cin, cout):
            return [nn.Conv2d(cin, cout, 4, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, True)]
        self.net = nn.Sequential(
            nn.Conv2d(1 + n_cond, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True),   # 32
            *down(ndf, ndf * 2),                                           # 16
            *down(ndf * 2, ndf * 4),                                       # 8
            *down(ndf * 4, ndf * 8),                                       # 4
            nn.Conv2d(ndf * 8, 1, 4, 1, 0))                                # 1 logit

    def forward(self, x, cond_onehot):
        cmap = cond_onehot[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        return self.net(torch.cat([x, cmap], 1)).view(-1)


def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


def to_temperature(x):
    """GAN output in [-1, 1] -> degrees C."""
    return (x + 1) / 2 * (C.GAN_T_MAX - C.GAN_T_MIN) + C.GAN_T_MIN


def from_temperature(T):
    return (T - C.GAN_T_MIN) / (C.GAN_T_MAX - C.GAN_T_MIN) * 2 - 1
