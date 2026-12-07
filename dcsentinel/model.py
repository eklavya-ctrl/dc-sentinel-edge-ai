"""SentinelNet - a tiny multi-task network for the edge.

One shared encoder, two heads:
  * DETECTION   : CenterNet-style anchor-free head on a 32x32 grid
                  (centre heat-map per class + box size + sub-pixel offset)
  * SEGMENTATION: U-Net style decoder back to full 128x128 resolution
                  (background / server / person / hotspot)

Edge design choices
  * depthwise-separable convolutions (MobileNet) -> ~10x fewer MACs than plain 3x3
  * shared backbone -> one forward pass gives both outputs (vs two models)
  * only Conv/BN/ReLU/Add/Resize/Sigmoid ops -> clean ONNX export and INT8 quantisation
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C


def cbr(cin, cout, k=3, s=1, g=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, groups=g, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DSBlock(nn.Module):
    """Depthwise 3x3 + pointwise 1x1, residual when the shape is unchanged."""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.dw = cbr(cin, cin, 3, stride, g=cin)
        self.pw = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.res = stride == 1 and cin == cout
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.pw(self.dw(x))
        return self.act(y + x) if self.res else self.act(y)


def _up(x):
    return F.interpolate(x, scale_factor=2.0, mode="nearest")


class SentinelNet(nn.Module):
    def __init__(self, width=(16, 32, 48, 64, 96), fpn=48, seg_ch=24,
                 n_det=len(C.DET_CLASSES), n_seg=len(C.SEG_CLASSES)):
        super().__init__()
        c0, c1, c2, c3, c4 = width
        # ---- encoder
        self.stem = cbr(1, c0, 3, 1)                                                 # 128
        self.e1 = nn.Sequential(DSBlock(c0, c1, 2), DSBlock(c1, c1))                 # 64
        self.e2 = nn.Sequential(DSBlock(c1, c2, 2), DSBlock(c2, c2))                 # 32
        self.e3 = nn.Sequential(DSBlock(c2, c3, 2), DSBlock(c3, c3))                 # 16
        self.e4 = nn.Sequential(DSBlock(c3, c4, 2), DSBlock(c4, c4), DSBlock(c4, c4))  # 8
        # ---- feature pyramid (top-down)
        self.l4, self.l3, self.l2 = cbr(c4, fpn, 1), cbr(c3, fpn, 1), cbr(c2, fpn, 1)
        self.f3, self.f2 = DSBlock(fpn, fpn), DSBlock(fpn, fpn)

        # ---- detection heads @ stride 4 (32 x 32)
        def head(cout, bias=0.0):
            h = nn.Sequential(cbr(fpn, fpn, 3), nn.Conv2d(fpn, cout, 1))
            nn.init.constant_(h[-1].bias, bias)
            return h
        self.hm = head(n_det, -2.19)       # prior prob 0.1 (CenterNet init)
        self.wh = head(2)
        self.off = head(2)

        # ---- segmentation decoder @ stride 2 -> 1
        self.s2 = cbr(fpn, seg_ch, 1)
        self.l1, self.l0 = cbr(c1, seg_ch, 1), cbr(c0, seg_ch, 1)
        self.d1, self.d0 = DSBlock(seg_ch, seg_ch), DSBlock(seg_ch, seg_ch)
        self.seg = nn.Conv2d(seg_ch, n_seg, 1)

    def forward(self, x):
        x0 = self.stem(x)
        x1 = self.e1(x0)
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        x4 = self.e4(x3)
        p3 = self.f3(_up(self.l4(x4)) + self.l3(x3))
        p2 = self.f2(_up(p3) + self.l2(x2))
        hm = torch.sigmoid(self.hm(p2))
        wh = self.wh(p2)
        off = self.off(p2)
        d1 = self.d1(_up(self.s2(p2)) + self.l1(x1))
        d0 = self.d0(_up(d1) + self.l0(x0))
        return hm, wh, off, self.seg(d0)


# ----------------------------------------------------------------------------
# CenterNet targets (NumPy, used by the data loader)
# ----------------------------------------------------------------------------
def _gaussian_radius(h, w, min_overlap=0.7):
    a1, b1 = 1, h + w
    c1 = w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2, b2, c2 = 4, 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def _draw_gaussian(heat, cx, cy, radius):
    d = 2 * radius + 1
    sigma = d / 6
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    g = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h, w = heat.shape
    l, r = min(cx, radius), min(w - cx, radius + 1)
    t, b = min(cy, radius), min(h - cy, radius + 1)
    heat[cy - t:cy + b, cx - l:cx + r] = np.maximum(heat[cy - t:cy + b, cx - l:cx + r],
                                                     g[radius - t:radius + b, radius - l:radius + r])


def build_targets(boxes: np.ndarray, n_det=len(C.DET_CLASSES)):
    g = C.IMG_SIZE // C.DET_STRIDE
    hm = np.zeros((n_det, g, g), np.float32)
    wh = np.zeros((2, g, g), np.float32)
    off = np.zeros((2, g, g), np.float32)
    mask = np.zeros((1, g, g), np.float32)
    for cls, x0, y0, x1, y1 in boxes:
        w, h = (x1 - x0) / C.DET_STRIDE, (y1 - y0) / C.DET_STRIDE
        cx, cy = (x0 + x1) / 2 / C.DET_STRIDE, (y0 + y1) / 2 / C.DET_STRIDE
        ix, iy = int(min(cx, g - 1)), int(min(cy, g - 1))
        r = max(0, int(_gaussian_radius(math.ceil(h), math.ceil(w))))
        _draw_gaussian(hm[int(cls)], ix, iy, r)
        wh[:, iy, ix] = (w, h)
        off[:, iy, ix] = (cx - ix, cy - iy)
        mask[0, iy, ix] = 1.0
    return hm, wh, off, mask


# ----------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------
def focal_loss(pred, gt):
    pred = pred.clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1.0 - pos
    pos_loss = torch.log(pred) * (1 - pred) ** 2 * pos
    neg_loss = torch.log(1 - pred) * pred ** 2 * (1 - gt) ** 4 * neg
    return -(pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1.0)


def reg_l1(pred, target, mask):
    return (torch.abs(pred - target) * mask).sum() / (2 * mask.sum() + 1e-4)


SEG_WEIGHTS = torch.tensor([0.5, 1.0, 1.5, 4.0])


def seg_loss(logits, gt):
    ce = F.cross_entropy(logits, gt, weight=SEG_WEIGHTS.to(logits.device))
    prob = logits.softmax(1)
    dice = 0.0
    for c in (2, 3):                                    # person, hotspot (small classes)
        p, t = prob[:, c], (gt == c).float()
        dice = dice + 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return ce + 0.5 * dice


def total_loss(out, tgt):
    hm, wh, off, seg = out
    l_hm = focal_loss(hm, tgt["hm"])
    l_wh = reg_l1(wh, tgt["wh"], tgt["mask"])
    l_off = reg_l1(off, tgt["off"], tgt["mask"])
    l_seg = seg_loss(seg, tgt["seg"])
    loss = l_hm + 0.1 * l_wh + l_off + l_seg
    return loss, {"hm": l_hm.item(), "wh": l_wh.item(), "off": l_off.item(), "seg": l_seg.item()}


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def count_macs(m: nn.Module, x: torch.Tensor) -> int:
    """Multiply-accumulates of all conv layers for one forward pass."""
    total = [0]

    def hook(mod, inp, out):
        k = mod.kernel_size[0] * mod.kernel_size[1]
        total[0] += out.numel() // out.shape[0] * (mod.in_channels // mod.groups) * k

    hs = [l.register_forward_hook(hook) for l in m.modules() if isinstance(l, nn.Conv2d)]
    was = m.training
    m.eval()
    m(x)
    m.train(was)
    for h in hs:
        h.remove()
    return total[0]
