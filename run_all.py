"""Run the whole pipeline end to end.

    python run_all.py               # train both models, export, quantise, benchmark, demo (~40 min on a 2-core CPU)
    python run_all.py --quick       # small/fast version to check everything works (~6 min)
    python run_all.py --skip-train  # reuse the weights already in weights/
"""
import argparse
import subprocess
import sys
import time


def step(title, *cmd):
    print(f"\n=== {title} ===", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, *cmd], check=True)
    print(f"--- done in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args()
    if not a.skip_train:
        if a.quick:
            step("1/5 Train SentinelNet (detection + segmentation)", "train_sentinel.py", "--epochs", "3", "--per-epoch", "800")
            step("2/5 Train conditional GAN (image generation)", "train_gan.py", "--n", "1200", "--epochs", "4")
        else:
            step("1/5 Train SentinelNet (detection + segmentation)", "train_sentinel.py")
            step("2/5 Train conditional GAN (image generation)", "train_gan.py")
    step("3/5 Export to ONNX + INT8 quantisation", "export_and_quantize.py")
    step("4/5 Benchmark (accuracy, latency, size, GAN check)", "benchmark.py", "--n", "200" if a.quick else "500")
    step("5/5 Edge monitor demo (simulated fan failure)", "edge_monitor.py")
    print("\nAll done. Start the dashboard with:  streamlit run app.py")


if __name__ == "__main__":
    main()
