"""Single-frame demo: run detection + segmentation on one thermal frame and
print the alerts. Optionally generate frames with the cGAN first.

    python demo.py                                # random simulated frame
    python demo.py --seed 4 --hotspot --person    # force a scenario
    python demo.py --input frame.npy              # your own radiometric frame (C)
    python demo.py --input photo.png --tmin 20 --tmax 80
    python demo.py --generate hotspot --count 4   # cGAN-generated frames
"""
import argparse
import json

import cv2
import numpy as np

from dcsentinel import config as C, simulator as S, viz as V
from dcsentinel.edge_runtime import GeneratorRuntime, SentinelRuntime, load_thermal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hotspot", action="store_true")
    ap.add_argument("--person", action="store_true")
    ap.add_argument("--generate", choices=C.GAN_CONDITIONS)
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--model", choices=["int8", "fp32"], default="int8")
    ap.add_argument("--tmin", type=float, default=20.0)
    ap.add_argument("--tmax", type=float, default=80.0)
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "demo.png"))
    args = ap.parse_args()

    if args.input:
        frames = [load_thermal(args.input, args.tmin, args.tmax)]
    elif args.generate:
        gen = GeneratorRuntime()
        frames = list(gen.generate(C.GAN_CONDITIONS.index(args.generate), args.count, seed=args.seed))
    else:
        rng = np.random.default_rng(args.seed)
        frames = [S.sample(rng, hotspot=True if args.hotspot else None, person=True if args.person else None)[0]]

    rt = SentinelRuntime(C.MODELS_DIR / f"sentinel_{args.model}.onnx")
    panels = []
    for T in frames:
        T, dets, seg, res = rt(T)
        panels.append(V.render_panel(T, dets, seg, res, scale=3))
        print(json.dumps({"latency_ms": round(res["latency_ms"], 2), "stats": res["stats"],
                          "alerts": res["alerts"]}, indent=1, default=float))
    h = max(p.shape[0] for p in panels)
    panels = [np.pad(p, ((0, h - p.shape[0]), (0, 0), (0, 0))) for p in panels]
    C.RESULTS_DIR.mkdir(exist_ok=True)
    cv2.imwrite(args.out, V.grid(panels, min(2, len(panels)), pad=6))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
