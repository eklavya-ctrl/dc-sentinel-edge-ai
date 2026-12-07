"""Drawing helpers (OpenCV only, works on the edge device)."""
from __future__ import annotations

import numpy as np
import cv2

from . import config as C

# BGR colours
SEG_COLORS = np.array([[0, 0, 0],          # background
                       [110, 110, 110],    # server
                       [255, 220, 0],      # person  (cyan)
                       [40, 40, 255]],     # hotspot (red)
                      np.uint8)
DET_COLORS = {0: (255, 220, 0), 1: (60, 60, 255)}
LEVEL_COLORS = {"CRITICAL": (60, 60, 255), "WARNING": (0, 190, 255),
                "SAFETY": (0, 140, 255), "INFO": (255, 220, 0), "OK": (90, 220, 90)}


def colorize(T: np.ndarray) -> np.ndarray:
    """Temperature (C) -> BGR inferno image with a fixed scale."""
    n = np.clip((T - C.VIS_T_MIN) / (C.VIS_T_MAX - C.VIS_T_MIN), 0, 1) ** C.VIS_GAMMA
    return cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def colorize_seg(seg: np.ndarray) -> np.ndarray:
    return SEG_COLORS[seg]


def _up(img: np.ndarray, scale: int) -> np.ndarray:
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def _colorbar(h: int) -> np.ndarray:
    ramp = np.linspace(C.VIS_T_MAX, C.VIS_T_MIN, h)[:, None].repeat(14, 1)
    bar = colorize(ramp)
    out = np.zeros((h, 46, 3), np.uint8)
    out[:, :14] = bar
    for t in (20, 40, 60, 80):
        y = int((C.VIS_T_MAX - t) / (C.VIS_T_MAX - C.VIS_T_MIN) * (h - 1))
        cv2.putText(out, f"{t}", (17, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1, cv2.LINE_AA)
    return out


def draw_detections(img: np.ndarray, dets: list, scale: int, analysis: dict | None = None):
    hot_info = {}
    if analysis:
        for h in analysis.get("hotspots", []):
            hot_info[h["id"]] = h
    for i, d in enumerate(dets):
        x0, y0, x1, y1 = [int(round(v * scale)) for v in d["box"]]
        col = DET_COLORS[d["cls"]]
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 2)
        if d["cls"] == 1 and i in hot_info:
            label = f"{hot_info[i]['t_max']:.0f}C U{hot_info[i]['u']}"
            col = LEVEL_COLORS[hot_info[i]["level"]]
        else:
            label = f"{C.DET_CLASSES[d['cls']]} {d['score']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(y0 - 4, th + 2)
        cv2.rectangle(img, (x0, ty - th - 3), (x0 + tw + 4, ty + 2), col, -1)
        cv2.putText(img, label, (x0 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def render_panel(T: np.ndarray, dets: list, seg: np.ndarray, analysis: dict,
                 scale: int = 4, fps: float | None = None, title: str = "",
                 bar_lines: int | None = None) -> np.ndarray:
    """Dashboard frame: [thermal + boxes | colourbar | segmentation overlay] + alert bar."""
    left = draw_detections(_up(colorize(T), scale), dets, scale, analysis)
    gray = cv2.cvtColor(cv2.cvtColor(colorize(T), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    segc = colorize_seg(seg)
    over = np.where(seg[..., None] > 0, (0.35 * gray + 0.65 * segc).astype(np.uint8), (0.6 * gray).astype(np.uint8))
    right = _up(over, scale)
    size = left.shape[0]
    top = np.concatenate([left, _colorbar(size), right], axis=1)

    cv2.putText(top, "Detection + radiometric reading", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(top, "Segmentation: server / person / hotspot", (size + 54, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # status bar
    alerts = analysis.get("alerts", [])
    if bar_lines:                                  # fixed height (video frames)
        alerts = alerts[:bar_lines - 1]
        lines = bar_lines
    else:
        lines = max(len(alerts), 1) + 1
    bar = np.full((22 * lines + 10, top.shape[1], 3), 24, np.uint8)
    st = analysis.get("stats", {})
    sm = st.get("server_mean", float("nan"))
    sm = "n/a" if sm != sm else f"{sm:.1f}C"
    head = (f"{title}  max {st.get('t_max', 0):.1f}C | server mean {sm} | "
            f"hot area {st.get('hot_area_pct', 0):.2f}% | people {st.get('persons', 0)}")
    if fps:
        head += f" | {fps:.0f} FPS"
    cv2.putText(bar, head, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    if not alerts:
        alerts = [{"level": "OK", "msg": "All clear - rack within thermal envelope"}]
    for k, a in enumerate(alerts):
        cv2.putText(bar, f"[{a['level']}] {a['msg']}", (8, 42 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    LEVEL_COLORS.get(a["level"], (255, 255, 255)), 1, cv2.LINE_AA)
    return np.concatenate([top, bar], axis=0)


def grid(images: list, cols: int, pad: int = 2) -> np.ndarray:
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    out = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad, 3), 30, np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        out[pad + r * (h + pad):pad + r * (h + pad) + h, pad + c * (w + pad):pad + c * (w + pad) + w] = im
    return out
