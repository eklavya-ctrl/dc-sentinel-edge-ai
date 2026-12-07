"""Procedural thermal-camera simulator for a data-centre server rack.

Real radiometric thermal datasets of data-centre racks are not publicly
available, so the project generates its own labelled data. Each frame is a
temperature map in degrees Celsius (like a FLIR Lepton / MLX90640 radiometric
frame) plus pixel-perfect labels:

  * segmentation mask : 0 background, 1 server, 2 person, 3 hotspot
  * detection boxes   : (class, x0, y0, x1, y1) with class 0 person, 1 hotspot

The scene contains things that make naive temperature thresholding fail:
warm-but-normal PSU exhausts, people (34-36 C, same range as hot servers),
low sensor resolution, blur, noise, fixed-pattern column noise and vignetting.

To use real data instead, replace `sample()` with a loader that returns the
same (temperature, mask, boxes) triple.
"""
from __future__ import annotations

import numpy as np
import cv2

from . import config as C

H = W = C.IMG_SIZE
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


# ----------------------------------------------------------------------------
# Scene description (pure parameters, no pixels) - makes animation easy
# ----------------------------------------------------------------------------
def sample_layout(rng: np.random.Generator, hotspot: bool | None = None,
                  person: bool | None = None) -> dict:
    """Randomly describe a scene. `hotspot` / `person` force presence (True),
    absence (False) or leave it random (None)."""
    layout = {
        "ambient": float(rng.uniform(18.0, 24.0)),   # cold-aisle air temperature
        "shift": (int(rng.integers(-2, 3)), int(rng.integers(-2, 3))),
        "servers": [], "hotspots": [], "persons": [],
    }

    # ---- fill the rack with 1U..4U servers and empty (blanking-panel) slots
    u = 0
    while u < C.RACK_UNITS:
        size = min(int(rng.choice([1, 1, 2, 2, 2, 3, 4])), C.RACK_UNITS - u)
        if rng.random() > 0.18:
            layout["servers"].append({
                "u": u, "size": size,
                "base": float(rng.uniform(26.0, 35.0)),   # front-panel temperature
                "psu": float(rng.uniform(2.0, 8.0)),      # normal PSU exhaust warmth
                "vent": float(rng.uniform(0.5, 2.0)),
                "psu_side": int(rng.integers(0, 2)),
            })
        u += size

    # ---- overheating hotspots (failed fan, blocked airflow, failing PSU ...)
    has_hot = (rng.random() < 0.55) if hotspot is None else hotspot
    if has_hot and layout["servers"]:
        for _ in range(int(rng.integers(1, 4))):
            layout["hotspots"].append({
                "server": int(rng.integers(len(layout["servers"]))),
                "fx": float(rng.uniform(0.08, 0.92)),
                "fy": float(rng.uniform(0.25, 0.75)),
                "sx": float(rng.uniform(2.0, 6.5)),
                "sy": float(rng.uniform(1.5, 4.0)),
                "peak": float(rng.uniform(50.0, 95.0)),   # absolute peak (C)
            })

    # ---- people walking in the aisle in front of the rack
    has_person = (rng.random() < 0.45) if person is None else person
    if has_person:
        for _ in range(1 if rng.random() < 0.75 else 2):
            layout["persons"].append({
                "cx": float(rng.uniform(8, W - 8)),
                "feet": float(rng.uniform(116, 150)),
                "h": float(rng.uniform(60, 115)),
                "swing": float(rng.uniform(-0.5, 0.5)),
                "t_skin": float(rng.uniform(33.5, 36.5)),
                "t_cloth": float(rng.uniform(28.0, 32.5)),
            })

    # ---- sensor imperfections
    layout["sensor"] = {
        "lowres": bool(rng.random() < 0.5),          # 64x64 sensor upsampled
        "blur": float(rng.uniform(0.5, 1.3)),
        "noise": float(rng.uniform(0.15, 1.0)),      # NETD-like noise (C)
        "fpn": float(rng.uniform(0.0, 0.4)),         # column fixed-pattern noise
        "vignette": float(rng.uniform(0.0, 2.5)),
        "seed": int(rng.integers(0, 2**31 - 1)),
    }
    return layout


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def _server_box(layout: dict, s: dict):
    dx, dy = layout["shift"]
    y0 = C.RACK_Y0 + dy + s["u"] * C.U_PX
    y1 = y0 + s["size"] * C.U_PX - 1               # 1-pixel gap between chassis
    return C.RACK_X0 + dx + 1, y0, C.RACK_X1 + dx - 1, y1


def _person(p: dict):
    """Rasterise a simple human silhouette. Returns (mask, temperature map)."""
    h, cx, top = p["h"], p["cx"], p["feet"] - p["h"]
    sw = p["swing"]
    skin = np.zeros((H, W), np.uint8)
    cloth = np.zeros((H, W), np.uint8)
    legs = np.zeros((H, W), np.uint8)

    def P(x, y):
        return int(round(x)), int(round(y))

    def th(f):
        return max(1, int(round(f * h)))

    cv2.ellipse(skin, P(cx, top + 0.075 * h), (th(0.052), th(0.07)), 0, 0, 360, 1, -1)  # head
    cv2.line(skin, P(cx, top + 0.13 * h), P(cx, top + 0.17 * h), 1, th(0.045))        # neck
    cv2.ellipse(cloth, P(cx, top + 0.33 * h), (th(0.12), th(0.18)), 0, 0, 360, 1, -1)  # torso
    for side in (-1, 1):
        sx = cx + side * 0.11 * h
        elbow = P(sx + side * 0.02 * h, top + 0.36 * h)
        hand = P(sx + side * 0.03 * h + side * sw * 0.08 * h, top + 0.52 * h)
        cv2.line(cloth, P(sx, top + 0.19 * h), elbow, 1, th(0.05))   # sleeve
        cv2.line(skin, elbow, hand, 1, th(0.04))                       # forearm
        foot = P(cx + side * (0.05 * h + abs(sw) * 0.10 * h), p["feet"])
        cv2.line(legs, P(cx + side * 0.05 * h, top + 0.5 * h), foot, 1, th(0.07))

    temp = np.zeros((H, W), np.float32)
    temp[legs > 0] = p["t_cloth"] - 1.5
    temp[cloth > 0] = p["t_cloth"]
    temp[skin > 0] = p["t_skin"]
    mask = (skin | cloth | legs) > 0
    # soften edges inside the silhouette (normalised convolution)
    m = mask.astype(np.float32)
    temp = cv2.GaussianBlur(temp * m, (0, 0), 1.0) / np.maximum(cv2.GaussianBlur(m, (0, 0), 1.0), 1e-3)
    return mask, temp


def _sensor(T: np.ndarray, s: dict) -> np.ndarray:
    rng = np.random.default_rng(s["seed"])
    if s["lowres"]:
        T = cv2.resize(cv2.resize(T, (C.GAN_SIZE, C.GAN_SIZE), interpolation=cv2.INTER_AREA),
                       (W, H), interpolation=cv2.INTER_LINEAR)
    T = cv2.GaussianBlur(T, (0, 0), s["blur"])
    r2 = ((XX - W / 2) ** 2 + (YY - H / 2) ** 2) / (W / 2) ** 2
    T = T - 0.5 * s["vignette"] * r2
    T = T + rng.normal(0, s["noise"], T.shape) + rng.normal(0, s["fpn"], (1, W))
    return np.round(T, 1).astype(np.float32)          # 0.1 C radiometric resolution


def render(layout: dict, clean: bool = False):
    """Render a layout -> (temperature C [H,W] float32, seg mask [H,W] uint8,
    boxes [N,5] float32 as (cls, x0, y0, x1, y1), x1/y1 exclusive)."""
    dx, dy = layout["shift"]
    amb = layout["ambient"]
    x0, x1 = C.RACK_X0 + dx, C.RACK_X1 + dx
    y0, y1 = C.RACK_Y0 + dy, C.RACK_Y1 + dy

    # background: aisle air, slightly warmer near the ceiling
    T = (amb + 1.5 * (1.0 - YY / H)).astype(np.float32)
    seg = np.zeros((H, W), np.uint8)

    # rack frame (posts + rails) and blanking panels
    T[max(y0 - 3, 0):min(y1 + 3, H), max(x0 - 4, 0):min(x1 + 4, W)] = amb + 1.6
    T[y0:y1, x0:x1] = amb + 1.0

    # servers
    for s in layout["servers"]:
        sx0, sy0, sx1, sy1 = _server_box(layout, s)
        width = sx1 - sx0
        T[sy0:sy1, sx0:sx1] = s["base"]
        vent_end = sx0 + int(0.55 * width)
        stripes = ((np.arange(sx0, vent_end) // 2) % 2 == 0).astype(np.float32)
        T[sy0:sy1, sx0:vent_end] += s["vent"] * stripes
        pw = int(0.14 * width)
        if s["psu_side"]:
            T[sy0:sy1, sx1 - pw:sx1] += s["psu"]
        else:
            T[sy0:sy1, sx0:sx0 + pw] += s["psu"]
        T[sy0 + 1, sx0 + 2] += 4.0                     # status LED
        seg[sy0:sy1, sx0:sx1] = 1

    # hotspots
    hot = np.zeros((H, W), np.float32)
    for hs in layout["hotspots"]:
        s = layout["servers"][hs["server"]]
        sx0, sy0, sx1, sy1 = _server_box(layout, s)
        cx = sx0 + hs["fx"] * (sx1 - sx0)
        cy = sy0 + hs["fy"] * max(sy1 - sy0, 1)
        box = np.zeros((H, W), np.float32)
        box[max(sy0 - 1, 0):sy1 + 1, max(sx0 - 1, 0):sx1 + 1] = 1.0   # heat stays in chassis
        g = np.exp(-((XX - cx) ** 2 / (2 * hs["sx"] ** 2) + (YY - cy) ** 2 / (2 * hs["sy"] ** 2)))
        base = T[int(np.clip(cy, 0, H - 1)), int(np.clip(cx, 0, W - 1))]
        hot = np.maximum(hot, max(hs["peak"] - base, 0.0) * g * box)
    T = T + hot
    hot_mask = (T >= C.HOTSPOT_T) & (hot > 2.0)

    # people (occlude everything behind them)
    person_masks = []
    for p in layout["persons"]:
        pm, pt = _person(p)
        T = np.where(pm, pt, T).astype(np.float32)
        hot_mask &= ~pm
        person_masks = [m & ~pm for m in person_masks] + [pm]

    seg[hot_mask] = 3
    for pm in person_masks:
        seg[pm] = 2

    boxes = []
    for pm in person_masks:
        if pm.sum() >= 12:
            ys, xs = np.nonzero(pm)
            boxes.append((0, xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    n, _, stats, _ = cv2.connectedComponentsWithStats(hot_mask.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= 3:
            boxes.append((1, x, y, x + w, y + h))

    if not clean:
        T = _sensor(T, layout["sensor"])
    return T.astype(np.float32), seg, np.asarray(boxes, np.float32).reshape(-1, 5)


def sample(rng: np.random.Generator, hotspot=None, person=None, clean=False):
    """One random labelled frame."""
    return render(sample_layout(rng, hotspot, person), clean=clean)


def condition_flags(cond: int):
    """GAN condition index -> (hotspot, person) flags."""
    return bool(cond & 1), bool(cond & 2)


def make_dataset(n: int, seed: int):
    """n labelled frames as arrays: temps [n,H,W], masks [n,H,W], list of boxes."""
    rng = np.random.default_rng(seed)
    temps = np.empty((n, H, W), np.float32)
    masks = np.empty((n, H, W), np.uint8)
    boxes = []
    for i in range(n):
        temps[i], masks[i], b = sample(rng)
        boxes.append(b)
    return temps, masks, boxes
