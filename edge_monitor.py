"""Edge monitoring loop - what runs on the Raspberry Pi / Jetson next to the rack.

Only needs numpy + opencv + onnxruntime. For every thermal frame it runs the
INT8 model, turns outputs into alerts, de-bounces them over time (so one noisy
frame never pages anybody), writes an annotated video and an alert log that a
DCIM / BMS system could ingest (JSON lines - swap the file for MQTT in production).

Sources
  --source sim     built-in scenario: a fan fails on one server and a technician
                   walks up to the rack (no camera needed)
  --source folder  every .npy / .csv (radiometric C) or image file in --input

    python edge_monitor.py --source sim
    python edge_monitor.py --source folder --input my_frames/ --tmin 20 --tmax 80
"""
import argparse
import copy
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from dcsentinel import config as C, simulator as S, viz as V
from dcsentinel.edge_runtime import SentinelRuntime, load_thermal
from dcsentinel.postprocess import AlertDebouncer


def sim_scenario(n=150, seed=7):
    """A server's fan fails (hotspot ramps 36 -> 88 C) while a technician walks in."""
    rng = np.random.default_rng(seed)
    base = S.sample_layout(rng, hotspot=False, person=False)
    mid = min(range(len(base["servers"])), key=lambda i: abs(base["servers"][i]["u"] - C.RACK_UNITS * 0.35))
    fault = {"server": mid, "fx": 0.72, "fy": 0.5, "sx": 4.5, "sy": 2.5, "peak": 36.0}
    tech = {"cx": -20.0, "feet": 128.0, "h": 98.0, "swing": 0.0, "t_skin": 35.0, "t_cloth": 30.0}
    for t in range(n):
        lay = copy.deepcopy(base)
        lay["hotspots"] = [dict(fault, peak=float(np.interp(t, [0, 20, 100, n], [36, 36, 88, 88])))]
        cx = float(np.interp(t, [0, 50, 80, 110, 140, n], [-25, -25, 55, 55, -25, -25]))
        walking = 50 < t < 80 or 110 < t < 140
        if -15 < cx < C.IMG_SIZE + 15:
            lay["persons"] = [dict(tech, cx=cx, swing=0.45 * np.sin(t * 0.6) if walking else 0.0)]
        lay["sensor"] = dict(base["sensor"], seed=seed * 1000 + t, lowres=False, noise=0.4)
        yield f"sim_{t:03d}", S.render(lay)[0]


def folder_frames(folder, t_min, t_max):
    exts = {".npy", ".csv", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() in exts:
            yield p.name, load_thermal(p, t_min, t_max)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["sim", "folder"], default="sim")
    ap.add_argument("--input", help="folder of thermal frames (for --source folder)")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--model", choices=["int8", "fp32"], default="int8")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tmin", type=float, default=20.0, help="temperature of black pixels (images)")
    ap.add_argument("--tmax", type=float, default=80.0, help="temperature of white pixels (images)")
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "edge_demo"))
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rt = SentinelRuntime(C.MODELS_DIR / f"sentinel_{args.model}.onnx", threads=args.threads)
    deb = AlertDebouncer()
    frames = sim_scenario(args.frames) if args.source == "sim" else folder_frames(args.input, args.tmin, args.tmax)

    writer, gif, lat, events = None, [], [], []
    log = open(out / "alerts.jsonl", "w")
    print(f"model {rt.path.name} | {args.threads} thread(s) | debounce {C.DEBOUNCE_FRAMES} frames")
    for i, (name, T) in enumerate(frames):
        T, dets, seg, res = rt(T)
        lat.append(res["total_ms"])
        fired, cleared = deb.update(res["alerts"])
        for a in fired:
            ev = {"ts": time.time(), "frame": name, "event": "ALERT", "level": a["level"],
                  "type": a["type"], "u": a.get("u"), "msg": a["msg"]}
            events.append(ev)
            log.write(json.dumps(ev) + "\n")
            print(f"  [{name}] ALERT {a['level']:8s} {a['msg']}")
        for k in cleared:
            ev = {"ts": time.time(), "frame": name, "event": "CLEARED", "type": k[0], "u": k[1], "level": k[2]}
            events.append(ev)
            log.write(json.dumps(ev) + "\n")
            print(f"  [{name}] cleared  {k[2]:8s} {k[0]} U{k[1]}" if k[1] else f"  [{name}] cleared  {k[0]}")
        if not args.no_video:
            panel = V.render_panel(T, dets, seg, res, scale=3, fps=1000 / res["total_ms"],
                                   title=name, bar_lines=5)
            if writer is None:
                h, w = panel.shape[:2]
                writer = cv2.VideoWriter(str(out / "edge_monitor.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
            writer.write(panel)
            if i % 3 == 0:
                small = cv2.resize(panel, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
                gif.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            if i in (30, 95, 120):
                cv2.imwrite(str(out / f"frame_{name}.png"), panel)
    log.close()
    if writer is not None:
        writer.release()
    if gif:
        gif[0].save(out / "edge_monitor.gif", save_all=True, append_images=gif[1:], duration=200, loop=0)

    lat = np.array(lat)
    summary = {"frames": int(len(lat)), "model": rt.path.name, "threads": args.threads,
               "mean_ms": float(lat.mean()), "p95_ms": float(np.percentile(lat, 95)),
               "fps": float(1000 / lat.mean()), "events": events}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{len(lat)} frames | {lat.mean():.2f} ms/frame ({1000 / lat.mean():.0f} FPS) | "
          f"{sum(e['event'] == 'ALERT' for e in events)} alerts -> {out}")


if __name__ == "__main__":
    main()
