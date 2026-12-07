"""Pre/post-processing and alert logic. NumPy only - this runs on the edge device
without PyTorch."""
from __future__ import annotations

import numpy as np

from . import config as C


def preprocess(T: np.ndarray) -> np.ndarray:
    """Temperature frame (C) [H,W] -> network input [1,1,H,W] float32."""
    return ((T.astype(np.float32) - C.T_MEAN) / C.T_SCALE)[None, None]


def _maxpool3(x: np.ndarray) -> np.ndarray:
    """3x3 max-pool, stride 1, same padding, over the last two axes."""
    p = np.pad(x, ((0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
    h, w = x.shape[1:]
    return np.max(np.stack([p[:, i:i + h, j:j + w] for i in range(3) for j in range(3)]), axis=0)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes a [N,4] and b [M,4] (x0, y0, x1, y1)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-6)


def decode_detections(hm: np.ndarray, wh: np.ndarray, off: np.ndarray,
                      threshold: float = C.DET_THRESHOLD, top_k: int = 30,
                      nms_iou: float = 0.5) -> list[dict]:
    """CenterNet decoding. hm [K,h,w] probabilities, wh/off [2,h,w] in grid units.
    Returns list of {cls, score, box(x0,y0,x1,y1) in input pixels}."""
    peaks = (hm == _maxpool3(hm)) & (hm >= threshold)
    cls, ys, xs = np.nonzero(peaks)
    scores = hm[cls, ys, xs]
    order = np.argsort(-scores)[:top_k]
    s = C.DET_STRIDE
    dets = []
    for k in order:
        c, y, x = cls[k], ys[k], xs[k]
        cx, cy = (x + off[0, y, x]) * s, (y + off[1, y, x]) * s
        w, h = max(wh[0, y, x], 0.25) * s, max(wh[1, y, x], 0.25) * s
        box = np.clip([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 0, C.IMG_SIZE)
        dets.append({"cls": int(c), "score": float(scores[k]), "box": box.astype(np.float32)})
    # light class-wise NMS (CenterNet rarely needs it, but cheap insurance)
    keep = []
    for d in dets:
        if all(d["cls"] != k["cls"] or box_iou(d["box"][None], k["box"][None])[0, 0] < nms_iou for k in keep):
            keep.append(d)
    return keep


def _robust_max(region: np.ndarray) -> float:
    """Mean of the 3 hottest pixels - robust to single-pixel sensor noise."""
    v = np.sort(region.ravel())
    return float(v[-3:].mean()) if v.size else float("nan")


def rack_unit(y: float) -> int:
    """Pixel row -> rack unit number (U1 at the bottom, like real racks)."""
    idx = int((y - C.RACK_Y0) // C.U_PX)
    return int(np.clip(C.RACK_UNITS - idx, 1, C.RACK_UNITS))


def analyse(T: np.ndarray, dets: list[dict], seg: np.ndarray,
            warn_t: float = C.WARN_T, crit_t: float = C.CRIT_T,
            restricted: bool = True) -> dict:
    """Turn raw model outputs into data-centre facts + alerts.

    Detection gives *where / how many*; segmentation gives *how much area*;
    the radiometric frame gives the *temperature*."""
    hotspots, persons, alerts = [], [], []
    for i, d in enumerate(dets):
        x0, y0, x1, y1 = [int(round(v)) for v in d["box"]]
        if d["cls"] == 1:
            region = T[max(y0, 0):max(y1, y0 + 1), max(x0, 0):max(x1, x0 + 1)]
            t_max = _robust_max(region)
            level = "CRITICAL" if t_max >= crit_t else "WARNING" if t_max >= warn_t else "INFO"
            u = rack_unit((y0 + y1) / 2)
            hotspots.append({"id": i, "t_max": t_max, "u": u, "level": level, "score": d["score"],
                             "box": [x0, y0, x1, y1]})
        else:
            persons.append({"id": i, "score": d["score"], "box": [x0, y0, x1, y1]})

    for h in sorted(hotspots, key=lambda z: -z["t_max"]):
        if h["level"] in ("CRITICAL", "WARNING"):
            alerts.append({"level": h["level"], "type": "hotspot", "u": h["u"],
                           "msg": f"Hotspot at U{h['u']}: {h['t_max']:.1f} C"})

    if persons:
        alerts.append({"level": "INFO" if not restricted else "SAFETY", "type": "person",
                       "msg": f"{len(persons)} person(s) in {'restricted ' if restricted else ''}aisle"})
        for p in persons:
            for h in hotspots:
                if h["level"] == "CRITICAL" and _box_gap(p["box"], h["box"]) < 12:
                    alerts.append({"level": "SAFETY", "type": "proximity", "u": h["u"],
                                   "msg": f"Person close to critical hotspot at U{h['u']}"})
                    break

    server_px = (seg == 1) | (seg == 3)
    stats = {
        "t_max": float(T.max()),
        "server_mean": float(T[server_px].mean()) if server_px.any() else float("nan"),
        "hot_area_pct": float(100.0 * (seg == 3).sum() / max(server_px.sum(), 1)),
        "person_area_pct": float(100.0 * (seg == 2).mean()),
        "persons": len(persons),
        "hotspots": len(hotspots),
    }
    return {"hotspots": hotspots, "persons": persons, "alerts": alerts, "stats": stats}


def _box_gap(a, b) -> float:
    dx = max(b[0] - a[2], a[0] - b[2], 0)
    dy = max(b[1] - a[3], a[1] - b[3], 0)
    return float(np.hypot(dx, dy))


class AlertDebouncer:
    """Edge-side temporal filter with hysteresis.

    * an alert must be seen in `n` consecutive frames before it fires
    * once active it clears only after being absent for `n` consecutive frames
    * a hotspot reading that moves by one rack unit (centre on a U boundary)
      is treated as the same alert
    Stops a single noisy frame from paging the on-call engineer."""

    def __init__(self, n: int = C.DEBOUNCE_FRAMES):
        self.n = n
        self.count, self.miss, self.active = {}, {}, set()

    def _key(self, a):
        key = (a["type"], a.get("u"), a["level"])
        if key[1] is not None:
            for k in self.count:
                if k[0] == key[0] and k[2] == key[2] and k[1] is not None and abs(k[1] - key[1]) <= 1:
                    return k
        return key

    def update(self, alerts: list[dict]) -> tuple[list[dict], list[tuple]]:
        seen = {}
        for a in alerts:
            seen.setdefault(self._key(a), a)
        fired, cleared = [], []
        for k in list(self.count):
            if k in seen:
                continue
            if k in self.active:
                self.miss[k] = self.miss.get(k, 0) + 1
                if self.miss[k] >= self.n:
                    self.active.discard(k)
                    self.count.pop(k)
                    self.miss.pop(k)
                    cleared.append(k)
            else:
                self.count.pop(k)          # pending alert vanished before confirming
        for k, a in seen.items():
            self.miss.pop(k, None)
            self.count[k] = self.count.get(k, 0) + 1
            if self.count[k] >= self.n and k not in self.active:
                self.active.add(k)
                fired.append(a)
        return fired, cleared
