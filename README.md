# DC-Sentinel: Edge AI Thermal and Safety Monitoring for Data Centres

**Course:** Edge AI and Robotics: Data Center Vision · **Lab Evaluation 2 (Project 2)**  
**Author:** Eklavya Srivastava (102308099)

This Python application uses all three computer-vision concepts the brief asks for:

| Concept | Where it is used | Model |
|---|---|---|
| **Object detection** | Finds **people** in the aisle and **overheating hotspots** on servers, with a box, confidence, temperature and rack unit (U) | SentinelNet detection head (CenterNet-style, anchor-free) |
| **Semantic segmentation** | Labels every pixel as **background / server / person / hotspot**, so the system knows *how much* of the rack is overheating | SentinelNet segmentation head (U-Net-style decoder) |
| **Image generation** | Generates new thermal frames on demand for **normal / hotspot / person / hotspot+person**, so there is training and test data for faults that rarely happen | Conditional DCGAN (cGAN) |

Both vision tasks share one tiny backbone (127 k parameters). The model is exported to **ONNX** and **INT8-quantised**, and it runs in a few milliseconds on a single CPU core. That fits an edge box such as a Raspberry Pi or Jetson mounted next to a rack with a low-cost thermal camera.

---

## 1. Problem

* Cooling failures start small. A failed fan or blocked airflow heats one server long before the room temperature sensors in the building management system (BMS) notice.
* Sending a video stream from every rack to the cloud costs bandwidth, adds delay, and stops working when the network does. Images of staff also raise privacy concerns.
* **Edge AI** runs the analysis on the spot and sends out only small alert messages (JSON). Raw frames never leave the data hall.

DC-Sentinel watches one rack through a radiometric thermal camera (every pixel is a temperature in °C, like a FLIR Lepton or MLX90640). It reports:

* **Hotspot alerts**: WARNING at 50 °C or above, CRITICAL at 70 °C or above, with the exact rack unit (for example, *"Hotspot at U14: 78.3 °C"*)
* **People in a restricted aisle**, plus a SAFETY alert when someone is close to a critical hotspot
* **Rack statistics**: maximum temperature, mean server temperature, and the percentage of server area that is overheating (from segmentation)
* **Temporal debouncing**: an alert fires only after it has been seen in 3 consecutive frames, so a single noisy frame never pages the on-call engineer

## 2. Architecture

```
                 ┌──────────────── EDGE DEVICE (numpy + OpenCV + ONNX Runtime) ─────────────────┐
 thermal camera  │                                                                               │
  128x128 (°C) ──┼─► normalise ─► SentinelNet INT8 ─┬─► detection head  ─► CenterNet decode ─┐    │
                 │                (shared encoder)  │   (32x32 grid: centre heat-map,        │    │
                 │                                  │    box size, offset; 2 classes)        ├─► alert logic ─► debounce ─► alerts.jsonl / MQTT
                 │                                  └─► segmentation head ─► argmax mask ────┘    │   (temperature from   (3 frames)     annotated video
                 │                                      (128x128, 4 classes)                      │    radiometric frame,                dashboard
                 └───────────────────────────────────────────────────────────────────────────────┘    rack-unit mapping)

 TRAINING SIDE (PyTorch):  thermal simulator ──► SentinelNet training ──► ONNX export ──► static INT8 PTQ
                           thermal simulator ──► conditional DCGAN ──► synthetic frames (rare faults, scenario tests)
```

**SentinelNet** (`dcsentinel/model.py`)
* Encoder: a stem followed by four stages of **depthwise-separable** blocks (MobileNet-style), 128 → 8 px
* Neck: a top-down feature pyramid down to stride 4
* Detection head: per-class centre heat-map (sigmoid), box width/height, sub-pixel offset, trained with focal loss and L1 loss
* Segmentation head: U-Net skip connections back to full resolution, trained with weighted cross-entropy and Dice loss
* One forward pass produces both outputs, so there is no second model to run on the edge device

**Conditional DCGAN** (`dcsentinel/gan.py`): the generator maps 64-D noise plus a one-hot condition to a 64×64 thermal frame, and the discriminator sees the image and the condition. Label smoothing is used during training.

**Thermal simulator** (`dcsentinel/simulator.py`): no public labelled thermal dataset of server racks exists, so the project renders its own. Each frame has 1U–4U servers, vent patterns, *warm-but-normal* PSU exhausts, overheating hotspots, people walking in the aisle, and sensor effects (low resolution, blur, noise, column fixed-pattern noise, vignetting). Labels are pixel-perfect. To use a real dataset, swap `simulator.sample()` for a loader that returns the same `(temperature, mask, boxes)` values.

## 3. Results

Measured by `benchmark.py` on 300 held-out frames, on a 2-core x86 cloud CPU. Re-run it on your own machine; numbers will differ.

SentinelNet: **127,146 parameters**, **118.3 M MACs** per 128x128 frame.

| Variant | Size (KB) | Latency 1 thread (ms) | p95 (ms) | FPS (1 thread) | Latency 2 threads (ms) | mAP@0.5 | AP person | AP hotspot | mIoU | IoU hotspot | IoU person |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 | 578 | 8.36 | 9.76 | 120 | 9.78 | 0.941 | 0.955 | 0.926 | 0.921 | 0.907 | 0.870 |
| ONNX Runtime FP32 | 506 | 3.09 | 3.99 | 324 | 1.81 | 0.941 | 0.955 | 0.926 | 0.921 | 0.907 | 0.870 |
| ONNX Runtime INT8 | 220 | 3.96 | 5.72 | 253 | 2.46 | 0.941 | 0.955 | 0.926 | 0.920 | 0.907 | 0.867 |
| Threshold baseline (no ML) | 0 | - | - | - | - | 0.412 | 0.000 | 0.824 | 0.609 | 0.875 | 0.064 |

End-to-end edge pipeline (INT8 inference + decoding + alert analysis, 1 thread): **4.25 ms/frame**.

### Conditional GAN check

Each condition: 100 generated frames judged by the INT8 detector; the same judge on 100 simulator frames (downsampled to 64x64 like the GAN) gives the reference.

| Condition | Generated: condition accuracy | hotspot rate | person rate | Simulator: condition accuracy |
|---|---|---|---|---|
| normal | 0.91 | 0.08 | 0.01 | 1.00 |
| hotspot | 0.76 | 0.85 | 0.10 | 0.99 |
| person | 0.31 | 0.31 | 0.41 | 0.97 |
| hotspot+person | 0.52 | 0.98 | 0.52 | 0.96 |

Generator latency (batch 1, 1 thread): 1.30 ms/frame.

**Takeaways**
* **Learning beats thresholds.** Simple temperature thresholds can find hotspots (AP 0.82), but they cannot tell a person (34 °C) from a warm server, so person AP is 0. SentinelNet reaches **mAP@0.5 0.94 and mIoU 0.92**.
* **ONNX Runtime is 2.7× faster than PyTorch** with identical accuracy: about **3 ms per frame (over 300 FPS) on one core**.
* **INT8 shrinks the model 2.3× (506 → 220 KB) with no measurable accuracy loss.** On this x86 CPU, INT8 is not faster than FP32. The model is so small that quantise/dequantise overhead outweighs the cheaper maths. INT8 speed-ups appear on ARM CPUs with dot-product instructions and on NPUs (Coral, Hailo, Jetson DLA), which is why QDQ format is used.
* **The GAN follows its condition** for *normal* (91 %) and *hotspot* (76 %) frames. The *person* conditions are weaker (31–52 %). Training was stopped at epoch 15 of 30 because of time. Running `python train_gan.py` for the full 30 epochs or more should improve this.

### Sample outputs

Detection and segmentation (INT8 model). Left: boxes with temperature and rack unit. Right: segmentation (grey server, cyan person, red hotspot).

![predictions](results/sample_predictions.png)

Image generation. Each row is one condition (normal, hotspot, person, hotspot+person). The left 6 frames come from the simulator; the right 6 are generated by the cGAN.

![gan](results/gan_real_vs_generated.png)

Edge monitor scenario: a fan fails on one server and a technician walks up. The log shows WARNING at 51 °C, a person in the aisle, CRITICAL at 71 °C, and a SAFETY alert for proximity. Alerts fire once each and clear cleanly thanks to debouncing (`results/edge_demo/`).

![edge](results/edge_demo/edge_monitor.gif)

![benchmark](results/benchmark.png)


## 4. Running it

Pre-trained ONNX models are included, so the demo works straight after installing. The cGAN generator is stored as `models/generator.onnx.part0` to `part3` because of GitHub's browser-upload size limit; the code joins the parts automatically. `weights/generator.pt` is not included (size); `python train_gan.py` recreates it. A screen-recorded walkthrough of the dashboard is in `results/DC_Sentinel_Demo.mp4`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py                         # dashboard: live monitor, cGAN generation, benchmark
python edge_monitor.py                       # edge loop on a simulated fan failure -> results/edge_demo/
python demo.py --seed 4 --hotspot --person   # one frame, prints alerts, saves results/demo.png
python demo.py --generate hotspot --count 4  # generate frames with the cGAN, then detect on them
```

Your own frames: `python demo.py --input frame.npy` takes a radiometric array in °C (any size, resized to 128×128). A grey-scale image works too with `--tmin/--tmax`: `python edge_monitor.py --source folder --input frames/` processes a whole folder.

Retrain everything:

```bash
python run_all.py            # train both models, export, quantise, benchmark, edge demo
python run_all.py --quick    # ~6-minute version that only checks everything runs
```

Or run each step on its own: `train_sentinel.py` → `train_gan.py` → `export_and_quantize.py` → `benchmark.py` → `edge_monitor.py`.

**On a Raspberry Pi or other edge box**, only the inference files are needed:

```bash
pip install -r requirements-edge.txt     # numpy, opencv-headless, onnxruntime, pillow (no PyTorch)
python edge_monitor.py --source folder --input /path/to/frames --no-video
```

## 5. Project structure

```
dc_sentinel/
├── app.py                   Streamlit dashboard (runs on the ONNX models only)
├── edge_monitor.py          edge loop: inference -> alerts -> debounce -> log + video
├── demo.py                  single-frame / cGAN demo
├── train_sentinel.py        trains the detection + segmentation network
├── train_gan.py             trains the conditional DCGAN
├── export_and_quantize.py   PyTorch -> ONNX FP32 -> ONNX INT8 (static PTQ, QDQ, per-channel)
├── benchmark.py             accuracy, latency, size, threshold baseline, GAN condition check
├── run_all.py               runs the whole pipeline
├── dcsentinel/
│   ├── config.py            camera / rack geometry, thresholds, paths
│   ├── simulator.py         labelled thermal-frame generator
│   ├── model.py             SentinelNet, CenterNet targets, losses
│   ├── gan.py               conditional DCGAN
│   ├── postprocess.py       decoding, alert logic, rack-unit mapping, debouncer (NumPy)
│   ├── edge_runtime.py      ONNX Runtime wrappers (the only ML code on the device)
│   ├── metrics.py           mAP@0.5 and mIoU
│   └── viz.py               colour maps and dashboard panels
├── weights/                 PyTorch checkpoints
├── models/                  sentinel_fp32.onnx, sentinel_int8.onnx, generator.onnx
└── results/                 benchmark report, plots, demo outputs
```

## 6. Edge-AI techniques used

1. **Efficient architecture**: depthwise-separable convolutions and a multi-task shared encoder, so one small network does two jobs.
2. **Framework-free deployment**: ONNX plus ONNX Runtime. The device needs no PyTorch.
3. **Post-training static INT8 quantisation** with 200 representative calibration frames (per-channel weights, QDQ format).
4. **Single-thread latency budget**: benchmarks use one core, the way a shared gateway would run.
5. **Edge-side decision making**: the device sends alerts, not video, and it keeps working offline.
6. **Temporal filtering on the device**: alerts are debounced over 3 frames to cut false alarms.
7. **Synthetic data**: the simulator plus the cGAN cover rare failure cases that would take months to collect from real racks.

## 7. Limitations and next steps

* All training data is simulated. Fine-tune on real radiometric frames from the target camera before trusting the alert thresholds.
* Rack geometry is a fixed calibration in `config.py`, which matches a bolted-down camera. A moving camera would also need rack-unit detection.
* The GAN works at 64×64. A small diffusion model would give sharper frames, at a higher sampling cost.
* Production next steps: an MQTT publisher in `edge_monitor.py`, a TensorRT or TFLite build for Jetson or Coral, and quantisation-aware training if INT8 accuracy drops on real data.
