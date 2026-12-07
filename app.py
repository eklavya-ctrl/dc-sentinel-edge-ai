"""DC-Sentinel dashboard.

    streamlit run app.py

Runs entirely on the ONNX models in models/ (no PyTorch needed), exactly as an
edge gateway would.
"""
import io
import json

import cv2
import numpy as np
import streamlit as st

from dcsentinel import config as C, simulator as S, viz as V
from dcsentinel.edge_runtime import GeneratorRuntime, SentinelRuntime, load_thermal

st.set_page_config(page_title="DC-Sentinel | Edge AI for data centres", page_icon="🌡️", layout="wide")


@st.cache_resource
def sentinel(model: str, threads: int):
    return SentinelRuntime(C.MODELS_DIR / f"sentinel_{model}.onnx", threads=threads)


@st.cache_resource
def generator():
    return GeneratorRuntime()


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def png_bytes(bgr):
    return cv2.imencode(".png", bgr)[1].tobytes()


def show_alerts(alerts):
    if not alerts:
        st.success("All clear: rack within thermal envelope, aisle empty.")
    for a in alerts:
        {"CRITICAL": st.error, "WARNING": st.warning, "SAFETY": st.warning}.get(a["level"], st.info)(
            f"**{a['level']}** · {a['msg']}")


# ---------------------------------------------------------------- sidebar
st.sidebar.title("DC-Sentinel")
st.sidebar.caption("Edge AI thermal & safety monitoring for server racks")
model = st.sidebar.radio("Model", ["int8", "fp32"], format_func=lambda m: f"SentinelNet {m.upper()} (ONNX)")
threads = st.sidebar.slider("CPU threads (edge = 1)", 1, 4, 1)
thr = st.sidebar.slider("Detection confidence", 0.05, 0.95, float(C.DET_THRESHOLD), 0.05)
warn_t = st.sidebar.slider("Warning above (C)", 40.0, 70.0, float(C.WARN_T), 1.0)
crit_t = st.sidebar.slider("Critical above (C)", 55.0, 95.0, float(C.CRIT_T), 1.0)
restricted = st.sidebar.checkbox("Aisle is a restricted zone", True)
rt = sentinel(model, threads)

st.title("🌡️ DC-Sentinel")
st.caption("Detection · Segmentation · Image generation, deployed as INT8 ONNX for edge devices")
tab_mon, tab_gen, tab_bench, tab_about = st.tabs(
    ["Live monitor", "Synthetic generation (cGAN)", "Edge benchmark", "How it works"])

# ---------------------------------------------------------------- monitor
with tab_mon:
    src = st.radio("Thermal source", ["Simulated camera", "Upload a frame"], horizontal=True)
    T = None
    if src == "Simulated camera":
        c1, c2, c3 = st.columns([2, 1, 1])
        scenario = c1.selectbox("Scenario", ["random", "normal", "hotspot", "person", "hotspot+person"])
        if "seed" not in st.session_state:
            st.session_state.seed = 3
        if c3.button("Next frame ▶"):
            st.session_state.seed += 1
        seed = c2.number_input("Seed", 0, 10_000, key="seed")
        rng = np.random.default_rng(int(seed))
        if scenario == "random":
            T = S.sample(rng)[0]
        else:
            hot, per = S.condition_flags(C.GAN_CONDITIONS.index(scenario))
            T = S.sample(rng, hotspot=hot, person=per)[0]
    else:
        up = st.file_uploader("Radiometric .npy / .csv (degrees C) or a grey-scale image",
                              type=["npy", "csv", "png", "jpg", "jpeg", "bmp"])
        c1, c2 = st.columns(2)
        tmin = c1.number_input("Image black = (C)", value=20.0)
        tmax = c2.number_input("Image white = (C)", value=80.0)
        if up is not None:
            suffix = "." + up.name.rsplit(".", 1)[-1].lower()
            path = C.RESULTS_DIR / f"_upload{suffix}"
            C.RESULTS_DIR.mkdir(exist_ok=True)
            path.write_bytes(up.getvalue())
            try:
                T = load_thermal(path, tmin, tmax)
            except Exception as e:  # noqa: BLE001 - show any parsing problem to the user
                st.error(f"Could not read the file: {e}")

    if T is not None:
        T, dets, seg, res = rt(T, thr, warn_t, crit_t, restricted)
        panel = V.render_panel(T, dets, seg, res, scale=4)
        st.image(rgb(panel), caption="Left: detections with radiometric reading and rack unit. "
                                     "Right: segmentation (grey server, cyan person, red hotspot).")
        s = res["stats"]
        m = st.columns(5)
        m[0].metric("Max temperature", f"{s['t_max']:.1f} °C")
        m[1].metric("Server mean", f"{s['server_mean']:.1f} °C")
        m[2].metric("Hotspot area", f"{s['hot_area_pct']:.2f} %")
        m[3].metric("People", s["persons"])
        m[4].metric("Inference", f"{res['latency_ms']:.1f} ms")
        show_alerts(res["alerts"])
        with st.expander("Detections"):
            st.dataframe([{"class": C.DET_CLASSES[d["cls"]], "score": round(d["score"], 3),
                           "box (x0,y0,x1,y1)": [int(v) for v in d["box"]]} for d in dets])
            if res["hotspots"]:
                st.dataframe([{"rack unit": f"U{h['u']}", "max °C": round(h["t_max"], 1), "level": h["level"]}
                              for h in res["hotspots"]])
        report = {"stats": s, "alerts": res["alerts"], "latency_ms": res["latency_ms"]}
        d1, d2 = st.columns(2)
        d1.download_button("Download annotated frame", png_bytes(panel), "dc_sentinel_frame.png", "image/png")
        d2.download_button("Download JSON report", json.dumps(report, indent=1, default=float),
                           "dc_sentinel_report.json", "application/json")

# ---------------------------------------------------------------- generation
with tab_gen:
    st.markdown("A **conditional DCGAN** generates new thermal frames for a chosen condition. "
                "Use it to create rare fault scenarios for training and to test that the detector reacts.")
    c1, c2, c3 = st.columns(3)
    cond = c1.selectbox("Condition", C.GAN_CONDITIONS, index=1)
    n = c2.slider("Frames", 4, 16, 8, 4)
    gseed = c3.number_input("Seed", 0, 10_000, 0, key="gseed")
    judge = st.checkbox("Run SentinelNet on the generated frames", True)
    if st.button("Generate ✨"):
        frames = generator().generate(C.GAN_CONDITIONS.index(cond), n, seed=int(gseed))
        tiles, n_hot, n_per = [], 0, 0
        for G in frames:
            if judge:
                G, dets, seg, res = rt(G, thr, warn_t, crit_t, restricted)
                n_hot += any(d["cls"] == 1 for d in dets)
                n_per += any(d["cls"] == 0 for d in dets)
                tiles.append(V.draw_detections(cv2.resize(V.colorize(G), None, fx=2, fy=2,
                                                          interpolation=cv2.INTER_NEAREST), dets, 2, res))
            else:
                tiles.append(cv2.resize(V.colorize(G), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        st.image(rgb(V.grid(tiles, 4, pad=4)), caption=f"{n} generated '{cond}' frames (64x64 → 128x128)")
        if judge:
            st.write(f"SentinelNet found a **hotspot in {n_hot}/{n}** and a **person in {n_per}/{n}** frames.")
        buf = io.BytesIO()
        np.save(buf, frames)
        st.download_button("Download frames (.npy, degrees C)", buf.getvalue(), f"generated_{cond}.npy")

# ---------------------------------------------------------------- benchmark
with tab_bench:
    md, png = C.RESULTS_DIR / "benchmark.md", C.RESULTS_DIR / "benchmark.png"
    if md.exists():
        st.markdown(md.read_text())
    if png.exists():
        st.image(str(png))
    if not md.exists():
        st.info("Run `python benchmark.py` to create the benchmark report.")
    st.subheader("Measure on this machine")
    if st.button("Run 200-frame latency test"):
        T0 = S.sample(np.random.default_rng(0))[0]
        for _ in range(20):
            rt.raw(T0)
        import time
        ts = []
        for _ in range(200):
            t0 = time.perf_counter()
            rt(T0, thr)
            ts.append((time.perf_counter() - t0) * 1000)
        ts = np.array(ts)
        st.write(f"{rt.path.name}, {threads} thread(s): mean **{ts.mean():.2f} ms**, "
                 f"p95 {np.percentile(ts, 95):.2f} ms → **{1000 / ts.mean():.0f} FPS** (inference + post-processing)")

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown(f"""
**Problem.** Cooling failures in a data centre start as a local hotspot on one server long before the
building management system's room sensors notice. A thermal camera per rack plus a small edge computer
can spot it in milliseconds, and people in the aisle need to be seen too (safety and access control).

**One network, two tasks: SentinelNet** ({C.IMG_SIZE}x{C.IMG_SIZE} thermal frame in)
- *Detection*: CenterNet-style head on a 32x32 grid → boxes for **person** and **hotspot**
- *Segmentation*: U-Net decoder → per-pixel **background / server / person / hotspot**
- Depthwise-separable convolutions and a shared encoder keep it tiny; exported to ONNX and INT8-quantised.

**Image generation: conditional DCGAN.** It generates 64x64 thermal frames for *normal / hotspot / person /
hotspot+person*. Faults are rare in real life, so generated frames supply training and test data.

**Edge logic.** Radiometric max temperature inside each hotspot box → WARNING ≥ {C.WARN_T:.0f} °C,
CRITICAL ≥ {C.CRIT_T:.0f} °C; box position → rack unit (U); alerts fire only after
{C.DEBOUNCE_FRAMES} consecutive frames (`edge_monitor.py`).
""")
