"""Edge benchmark: accuracy, latency and size of every deployment variant,
a classical (threshold) baseline, and a check of the generative model.

Writes results/benchmark.json, results/benchmark.md, results/benchmark.png,
results/sample_predictions.png

    python benchmark.py --n 500
"""
import argparse
import json
import os
import platform
import time

import cv2
import matplotlib
import numpy as np
import onnxruntime as ort

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dcsentinel import config as C, simulator as S, viz as V  # noqa: E402
from dcsentinel.edge_runtime import GeneratorRuntime, SentinelRuntime  # noqa: E402
from dcsentinel.metrics import DetMeter, SegMeter  # noqa: E402
from dcsentinel.postprocess import analyse, decode_detections, preprocess  # noqa: E402


# ---------------------------------------------------------------- backends
def ort_backend(path, threads):
    rt = SentinelRuntime(path, threads=threads)
    return lambda T: rt.raw(T)


def torch_backend(threads):
    import torch
    from dcsentinel.model import SentinelNet
    torch.set_num_threads(threads)
    net = SentinelNet()
    net.load_state_dict(torch.load(C.WEIGHTS_DIR / "sentinel.pt", map_location="cpu"))
    net.eval()

    def run(T):
        with torch.no_grad():
            return [o[0].numpy() for o in net(torch.from_numpy(preprocess(T)))]
    return run


def classical_seg_det(T):
    """Hand-tuned temperature thresholds - what you get without learning."""
    hot = T >= C.HOTSPOT_T
    person = (T >= 32.5) & (T <= 37.5)
    server = (T >= 25.5) & ~hot & ~person
    seg = np.zeros(T.shape, np.uint8)
    seg[server], seg[person], seg[hot] = 1, 2, 3
    dets = []
    for cls, m, min_area in ((1, hot, 3), (0, person, 60)):
        n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a >= min_area:
                dets.append({"cls": cls, "score": 1.0, "box": np.array([x, y, x + w, y + h], np.float32)})
    return dets, seg


def evaluate(fn, data, classical=False):
    temps, masks, boxes = data
    det, seg = DetMeter(len(C.DET_CLASSES)), SegMeter(len(C.SEG_CLASSES))
    for T, m, b in zip(temps, masks, boxes):
        if classical:
            d, s = classical_seg_det(T)
        else:
            hm, wh, off, sg = fn(T)
            d, s = decode_detections(hm, wh, off, threshold=0.05), sg.argmax(0)
        det.update(d, b)
        seg.update(s, m)
    ap, iou = det.ap(), seg.iou()
    pr = det.precision_recall(C.DET_THRESHOLD if not classical else 0.5)
    return {"AP50_person": ap[0], "AP50_hotspot": ap[1], "mAP50": ap.mean(),
            **{f"IoU_{c}": v for c, v in zip(C.SEG_CLASSES, iou)}, "mIoU": iou.mean(),
            "hotspot_precision": pr[1][0], "hotspot_recall": pr[1][1]}


def latency(fn, T, n=200, warmup=20):
    for _ in range(warmup):
        fn(T)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(T)
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return float(ts.mean()), float(np.percentile(ts, 95))


# ---------------------------------------------------------------- GAN check
def gan_check(n_per_cond=100):
    """Does the generator honour its condition? Generate frames for each
    condition and let the (independent) INT8 detector judge them. The same
    judge is applied to simulator frames as a reference ceiling."""
    gen = GeneratorRuntime()
    judge = SentinelRuntime(C.MODELS_DIR / "sentinel_int8.onnx")
    rows = []
    rng = np.random.default_rng(5)
    for k, name in enumerate(C.GAN_CONDITIONS):
        want_hot, want_per = S.condition_flags(k)
        fake = gen.generate(k, n_per_cond, seed=100 + k)
        real = []
        for _ in range(n_per_cond):
            T, _, _ = S.sample(rng, hotspot=want_hot, person=want_per)
            real.append(cv2.resize(cv2.resize(T, (64, 64), interpolation=cv2.INTER_AREA), (128, 128)))
        res = {}
        for tag, frames in (("generated", fake), ("simulator", real)):
            hot = per = ok = 0
            for T in frames:
                dets = judge(T)[1]
                h = any(d["cls"] == 1 for d in dets)
                p = any(d["cls"] == 0 for d in dets)
                hot += h
                per += p
                ok += (h == want_hot) and (p == want_per)
            res[tag] = {"hotspot_rate": hot / len(frames), "person_rate": per / len(frames),
                        "condition_accuracy": ok / len(frames)}
        rows.append({"condition": name, **res})
    z = np.random.default_rng(0).standard_normal((1, 64)).astype(np.float32)
    c = np.eye(4, dtype=np.float32)[[1]]
    lat = latency(lambda _: gen.sess.run(None, {"z": z, "condition": c}), None, n=50, warmup=5)
    return rows, lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="test frames")
    args = ap.parse_args()
    C.RESULTS_DIR.mkdir(exist_ok=True)
    cores = os.cpu_count() or 1

    print(f"generating {args.n} held-out test frames ...")
    data = S.make_dataset(args.n, seed=2026)
    T0 = data[0][0]

    variants = []
    try:
        import torch  # noqa: F401
        variants.append(("PyTorch FP32", None, torch_backend))
    except ImportError:
        pass
    variants += [("ONNX Runtime FP32", C.MODELS_DIR / "sentinel_fp32.onnx", None),
                 ("ONNX Runtime INT8", C.MODELS_DIR / "sentinel_int8.onnx", None)]

    rows = []
    for name, path, maker in variants:
        f1 = maker(1) if maker else ort_backend(path, 1)
        acc = evaluate(f1, data)
        l1, p1 = latency(f1, T0)
        fN = maker(cores) if maker else ort_backend(path, cores)
        lN, _ = latency(fN, T0)
        size = (path.stat().st_size if path else (C.WEIGHTS_DIR / "sentinel.pt").stat().st_size) / 1024
        rows.append({"variant": name, "size_kb": size, "lat_1t_ms": l1, "p95_1t_ms": p1,
                     "fps_1t": 1000 / l1, f"lat_{cores}t_ms": lN, **acc})
        print(f"{name:20s} mAP50={acc['mAP50']:.3f} mIoU={acc['mIoU']:.3f} "
              f"1-thread {l1:.2f} ms ({1000 / l1:.0f} FPS)  size {size:.0f} KB")
    base = evaluate(None, data, classical=True)
    rows.append({"variant": "Threshold baseline (no ML)", "size_kb": 0, "lat_1t_ms": float("nan"),
                 "p95_1t_ms": float("nan"), "fps_1t": float("nan"), f"lat_{cores}t_ms": float("nan"), **base})
    print(f"{'Threshold baseline':20s} mAP50={base['mAP50']:.3f} mIoU={base['mIoU']:.3f}")

    # end-to-end edge pipeline (inference + decode + analysis) on INT8
    rt = SentinelRuntime(C.MODELS_DIR / "sentinel_int8.onnx", threads=1)
    e2e, _ = latency(lambda T: rt(T), T0)

    macs = params = None
    try:
        import torch
        from dcsentinel.model import SentinelNet, count_macs, count_params
        net = SentinelNet()
        macs, params = count_macs(net, torch.zeros(1, 1, C.IMG_SIZE, C.IMG_SIZE)), count_params(net)
    except ImportError:
        pass

    print("checking the conditional GAN ...")
    gan_rows, gan_lat = gan_check()
    for r in gan_rows:
        print(f"  {r['condition']:15s} generated acc {r['generated']['condition_accuracy']:.2f} | "
              f"simulator acc {r['simulator']['condition_accuracy']:.2f}")

    out = {"machine": {"cpu": platform.processor() or platform.machine(), "cores": cores,
                       "python": platform.python_version(), "onnxruntime": ort.__version__},
           "test_frames": args.n, "params": params, "macs": macs, "variants": rows,
           "pipeline_ms_int8_1t": e2e, "gan": gan_rows, "gan_latency_ms": gan_lat[0]}
    (C.RESULTS_DIR / "benchmark.json").write_text(json.dumps(out, indent=1, default=float))
    write_markdown(out, cores)
    plot(out, cores)
    sample_figure()
    print(f"results -> {C.RESULTS_DIR}")


def write_markdown(out, cores):
    f = lambda v, d=3: "-" if v != v else f"{v:.{d}f}"  # noqa: E731  (NaN -> "-")
    L = [f"# DC-Sentinel benchmark ({out['test_frames']} held-out frames, {out['machine']['cpu']}, "
         f"{cores} cores, onnxruntime {out['machine']['onnxruntime']})", ""]
    if out["params"]:
        L += [f"SentinelNet: **{out['params']:,} parameters**, **{out['macs'] / 1e6:.1f} M MACs** per 128x128 frame.", ""]
    L += ["| Variant | Size (KB) | Latency 1 thread (ms) | p95 (ms) | FPS (1 thread) | "
          f"Latency {cores} threads (ms) | mAP@0.5 | AP person | AP hotspot | mIoU | IoU hotspot | IoU person |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["variants"]:
        L.append(f"| {r['variant']} | {f(r['size_kb'], 0)} | {f(r['lat_1t_ms'], 2)} | {f(r['p95_1t_ms'], 2)} | "
                 f"{f(r['fps_1t'], 0)} | {f(r[f'lat_{cores}t_ms'], 2)} | {f(r['mAP50'])} | {f(r['AP50_person'])} | "
                 f"{f(r['AP50_hotspot'])} | {f(r['mIoU'])} | {f(r['IoU_hotspot'])} | {f(r['IoU_person'])} |")
    L += ["", f"End-to-end edge pipeline (INT8 inference + decoding + alert analysis, 1 thread): "
          f"**{out['pipeline_ms_int8_1t']:.2f} ms/frame**.", "",
          "## Conditional GAN check", "",
          "Each condition: 100 generated frames judged by the INT8 detector; the same judge on 100 simulator "
          "frames (downsampled to 64x64 like the GAN) gives the reference.", "",
          "| Condition | Generated: condition accuracy | hotspot rate | person rate | Simulator: condition accuracy |",
          "|---|---|---|---|---|"]
    for r in out["gan"]:
        g, s = r["generated"], r["simulator"]
        L.append(f"| {r['condition']} | {g['condition_accuracy']:.2f} | {g['hotspot_rate']:.2f} | "
                 f"{g['person_rate']:.2f} | {s['condition_accuracy']:.2f} |")
    L += ["", f"Generator latency (batch 1, 1 thread): {out['gan_latency_ms']:.2f} ms/frame."]
    (C.RESULTS_DIR / "benchmark.md").write_text("\n".join(L) + "\n")


def plot(out, cores):
    rows = [r for r in out["variants"] if r["size_kb"] > 0]
    names = [r["variant"].replace("ONNX Runtime", "ORT") for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    specs = [("lat_1t_ms", "Latency, 1 thread (ms)", "#3b6fb6"), ("size_kb", "Model size (KB)", "#7a7a7a")]
    for a, (k, t, col) in zip(ax[:2], specs):
        a.bar(names, [r[k] for r in rows], color=col)
        a.set_title(t)
        for i, r in enumerate(rows):
            a.text(i, r[k], f"{r[k]:.1f}", ha="center", va="bottom", fontsize=9)
    allr = out["variants"]
    x = np.arange(len(allr))
    ax[2].bar(x - 0.2, [r["mAP50"] for r in allr], 0.4, label="mAP@0.5", color="#d1495b")
    ax[2].bar(x + 0.2, [r["mIoU"] for r in allr], 0.4, label="mIoU", color="#edae49")
    ax[2].set_xticks(x, [r["variant"].replace("ONNX Runtime", "ORT").replace(" (no ML)", "") for r in allr],
                     rotation=15, fontsize=8)
    ax[2].set_ylim(0, 1)
    ax[2].legend(fontsize=8)
    ax[2].set_title("Accuracy")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(C.RESULTS_DIR / "benchmark.png", dpi=130)
    plt.close(fig)


def sample_figure():
    rt = SentinelRuntime(C.MODELS_DIR / "sentinel_int8.onnx")
    rng = np.random.default_rng(31)
    panels = []
    for hot, per in ((True, False), (True, True), (False, True), (True, True)):
        T, _, _ = S.sample(rng, hotspot=hot, person=per)
        T, dets, seg, res = rt(T)
        panels.append(V.render_panel(T, dets, seg, res, scale=3))
    h = max(p.shape[0] for p in panels)
    panels = [np.pad(p, ((0, h - p.shape[0]), (0, 0), (0, 0))) for p in panels]
    cv2.imwrite(str(C.RESULTS_DIR / "sample_predictions.png"), V.grid(panels, 2, pad=6))


if __name__ == "__main__":
    main()
