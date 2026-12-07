"""ONNX Runtime inference wrappers - the only ML code that ships to the edge
device. Dependencies: numpy, opencv-python, onnxruntime (no PyTorch)."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from . import config as C
from .postprocess import analyse, decode_detections, preprocess


def _model_source(path: Path):
    """Model path, or the joined bytes of a model stored as <name>.part0, .part1, ...
    (large models are split to fit GitHub's browser-upload limit)."""
    if path.exists():
        return str(path)
    parts = sorted(path.parent.glob(path.name + ".part*"), key=lambda q: int(q.suffix[5:]))
    if not parts:
        raise FileNotFoundError(path)
    return b"".join(q.read_bytes() for q in parts)


def _session(path: Path, threads: int) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(_model_source(Path(path)), so, providers=["CPUExecutionProvider"])


class SentinelRuntime:
    """Thermal frame (C) -> detections, segmentation, alerts."""

    def __init__(self, model_path=C.MODELS_DIR / "sentinel_int8.onnx", threads: int = 1):
        self.path = Path(model_path)
        self.sess = _session(self.path, threads)
        self.inp = self.sess.get_inputs()[0].name

    def raw(self, T: np.ndarray):
        hm, wh, off, seg = self.sess.run(None, {self.inp: preprocess(T)})
        return hm[0], wh[0], off[0], seg[0]

    def __call__(self, T: np.ndarray, threshold: float = C.DET_THRESHOLD,
                 warn_t: float = C.WARN_T, crit_t: float = C.CRIT_T, restricted: bool = True):
        if T.shape != (C.IMG_SIZE, C.IMG_SIZE):
            T = cv2.resize(T.astype(np.float32), (C.IMG_SIZE, C.IMG_SIZE), interpolation=cv2.INTER_AREA)
        t0 = time.perf_counter()
        hm, wh, off, seg = self.raw(T)
        infer_ms = (time.perf_counter() - t0) * 1000
        dets = decode_detections(hm, wh, off, threshold)
        seg = seg.argmax(0).astype(np.uint8)
        result = analyse(T, dets, seg, warn_t, crit_t, restricted)
        result["latency_ms"] = infer_ms
        result["total_ms"] = (time.perf_counter() - t0) * 1000
        return T, dets, seg, result


class GeneratorRuntime:
    """Conditional generator: condition index -> synthetic thermal frames (C)."""

    def __init__(self, model_path=C.MODELS_DIR / "generator.onnx", threads: int = 1):
        self.sess = _session(Path(model_path), threads)

    def generate(self, cond: int, n: int = 8, seed: int = 0, size: int = C.IMG_SIZE) -> np.ndarray:
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n, 64)).astype(np.float32)
        c = np.zeros((n, len(C.GAN_CONDITIONS)), np.float32)
        c[:, cond] = 1.0
        x = self.sess.run(None, {"z": z, "condition": c})[0][:, 0]
        T = (x + 1) / 2 * (C.GAN_T_MAX - C.GAN_T_MIN) + C.GAN_T_MIN
        if size != T.shape[-1]:
            T = np.stack([cv2.resize(t, (size, size), interpolation=cv2.INTER_LINEAR) for t in T])
        return T.astype(np.float32)


def load_thermal(path, t_min: float = 20.0, t_max: float = 80.0) -> np.ndarray:
    """Load a thermal frame. .npy / .csv = radiometric degrees C (any size);
    an image (png/jpg) = grey-scale mapped linearly to [t_min, t_max]."""
    path = Path(path)
    if path.suffix == ".npy":
        T = np.load(path).astype(np.float32)
    elif path.suffix == ".csv":
        T = np.loadtxt(path, delimiter=",").astype(np.float32)
    else:
        g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise ValueError(f"cannot read {path}")
        T = t_min + g.astype(np.float32) / 255.0 * (t_max - t_min)
    return T
