# DC-Sentinel benchmark (300 held-out frames, x86_64, 2 cores, onnxruntime 1.29.0)

SentinelNet: **127,146 parameters**, **118.3 M MACs** per 128x128 frame.

| Variant | Size (KB) | Latency 1 thread (ms) | p95 (ms) | FPS (1 thread) | Latency 2 threads (ms) | mAP@0.5 | AP person | AP hotspot | mIoU | IoU hotspot | IoU person |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 | 578 | 8.36 | 9.76 | 120 | 9.78 | 0.941 | 0.955 | 0.926 | 0.921 | 0.907 | 0.870 |
| ONNX Runtime FP32 | 506 | 3.09 | 3.99 | 324 | 1.81 | 0.941 | 0.955 | 0.926 | 0.921 | 0.907 | 0.870 |
| ONNX Runtime INT8 | 220 | 3.96 | 5.72 | 253 | 2.46 | 0.941 | 0.955 | 0.926 | 0.920 | 0.907 | 0.867 |
| Threshold baseline (no ML) | 0 | - | - | - | - | 0.412 | 0.000 | 0.824 | 0.609 | 0.875 | 0.064 |

End-to-end edge pipeline (INT8 inference + decoding + alert analysis, 1 thread): **4.25 ms/frame**.

## Conditional GAN check

Each condition: 100 generated frames judged by the INT8 detector; the same judge on 100 simulator frames (downsampled to 64x64 like the GAN) gives the reference.

| Condition | Generated: condition accuracy | hotspot rate | person rate | Simulator: condition accuracy |
|---|---|---|---|---|
| normal | 0.91 | 0.08 | 0.01 | 1.00 |
| hotspot | 0.76 | 0.85 | 0.10 | 0.99 |
| person | 0.31 | 0.31 | 0.41 | 0.97 |
| hotspot+person | 0.52 | 0.98 | 0.52 | 0.96 |

Generator latency (batch 1, 1 thread): 1.30 ms/frame.
