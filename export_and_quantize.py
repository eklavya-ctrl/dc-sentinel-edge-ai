"""Edge deployment step: PyTorch -> ONNX (FP32) -> ONNX INT8.

  models/sentinel_fp32.onnx   detection + segmentation, float32
  models/sentinel_int8.onnx   same network, static post-training INT8 (QDQ)
  models/generator.onnx       conditional GAN generator

    python export_and_quantize.py
"""
import argparse
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from dcsentinel import config as C, simulator as S
from dcsentinel.gan import N_COND, NZ, Generator
from dcsentinel.model import SentinelNet
from dcsentinel.postprocess import preprocess

warnings.filterwarnings("ignore")   # exporter deprecation chatter


def export(model, args, path, input_names, output_names, dynamic_axes=None):
    """torch.onnx.export that works across PyTorch versions."""
    kw = dict(input_names=input_names, output_names=output_names, opset_version=17,
              dynamic_axes=dynamic_axes, do_constant_folding=True)
    try:
        torch.onnx.export(model, args, str(path), dynamo=False, **kw)       # torch >= 2.5
    except TypeError:
        torch.onnx.export(model, args, str(path), **kw)                     # older torch
    onnx.checker.check_model(onnx.load(str(path)))


class ThermalCalibration(CalibrationDataReader):
    """Feeds representative simulated frames so INT8 ranges match real data."""

    def __init__(self, n=200, seed=99):
        rng = np.random.default_rng(seed)
        self.data = iter([{"thermal": preprocess(S.sample(rng)[0])} for _ in range(n)])

    def get_next(self):
        return next(self.data, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", type=int, default=200)
    args = ap.parse_args()
    C.MODELS_DIR.mkdir(exist_ok=True)

    # ---------------- SentinelNet
    net = SentinelNet()
    net.load_state_dict(torch.load(C.WEIGHTS_DIR / "sentinel.pt", map_location="cpu"))
    net.eval()
    x = torch.from_numpy(preprocess(S.sample(np.random.default_rng(1))[0]))
    fp32 = C.MODELS_DIR / "sentinel_fp32.onnx"
    export(net, (x,), fp32, ["thermal"], ["heatmap", "wh", "offset", "seg_logits"])

    sess = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = [o.numpy() for o in net(x)]
    got = sess.run(None, {"thermal": x.numpy()})
    diff = max(float(np.abs(a - b).max()) for a, b in zip(ref, got))
    print(f"[export] {fp32.name}: max |torch - onnx| = {diff:.2e}")

    pre = C.MODELS_DIR / "sentinel_pre.onnx"
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)   # fuse Conv+BN, shape inference
    int8 = C.MODELS_DIR / "sentinel_int8.onnx"
    quantize_static(str(pre), str(int8), ThermalCalibration(args.calib),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)
    pre.unlink()
    print(f"[quant ] {int8.name}: {fp32.stat().st_size / 1024:.0f} KB -> {int8.stat().st_size / 1024:.0f} KB")

    # ---------------- Generator (cGAN)
    if not (C.WEIGHTS_DIR / "generator.pt").exists():
        print("[export] weights/generator.pt not found - run train_gan.py first; keeping the existing generator model")
        return
    G = Generator()
    G.load_state_dict(torch.load(C.WEIGHTS_DIR / "generator.pt", map_location="cpu"))
    G.eval()
    gpath = C.MODELS_DIR / "generator.onnx"
    z, c = torch.randn(2, NZ), torch.eye(N_COND)[[1, 2]]
    export(G, (z, c), gpath, ["z", "condition"], ["image"],
           dynamic_axes={"z": {0: "batch"}, "condition": {0: "batch"}, "image": {0: "batch"}})
    gs = ort.InferenceSession(str(gpath), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        gd = float(np.abs(G(z, c).numpy() - gs.run(None, {"z": z.numpy(), "condition": c.numpy()})[0]).max())
    print(f"[export] {gpath.name}: max |torch - onnx| = {gd:.2e}, {gpath.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
