"""Central configuration for DC-Sentinel.

Everything that a deployment engineer would tune for a specific camera / rack
lives here, so the rest of the code never hard-codes numbers.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights"          # PyTorch checkpoints (training side)
MODELS_DIR = ROOT / "models"            # ONNX models (edge side)
RESULTS_DIR = ROOT / "results"          # benchmarks, plots, demo outputs

# ---------------------------------------------------------------- sensor / frame
IMG_SIZE = 128                          # thermal frame fed to SentinelNet (H = W)
GAN_SIZE = 64                           # resolution of the generative model
DET_STRIDE = 4                          # detection grid = 128 / 4 = 32 x 32

# Temperature normalisation (degrees Celsius)
T_MEAN, T_SCALE = 30.0, 15.0            # SentinelNet input: (T - 30) / 15
GAN_T_MIN, GAN_T_MAX = 15.0, 95.0       # GAN works in [-1, 1] over this range
VIS_T_MIN, VIS_T_MAX = 18.0, 85.0       # colour-map range for display
VIS_GAMMA = 0.55                        # <1 spreads the 20-40 C band so people/servers are visible

# ---------------------------------------------------------------- fixed camera / rack geometry
# The edge camera is bolted in front of one rack, so geometry is a one-time
# calibration. The simulator jitters it by a couple of pixels for robustness.
RACK_X0, RACK_X1 = 24, 104              # inner face of the rack (x, pixels)
RACK_Y0 = 9                             # top of U-slot 1 (y, pixels)
RACK_UNITS = 22                         # number of rack units visible
U_PX = 5                                # pixels per rack unit
RACK_Y1 = RACK_Y0 + RACK_UNITS * U_PX   # bottom of the last slot

# ---------------------------------------------------------------- classes
DET_CLASSES = ["person", "hotspot"]                       # detection head
SEG_CLASSES = ["background", "server", "person", "hotspot"]  # segmentation head
GAN_CONDITIONS = ["normal", "hotspot", "person", "hotspot+person"]

# ---------------------------------------------------------------- alert policy
HOTSPOT_T = 45.0          # simulator ground truth: surface >= 45 C is a hotspot
WARN_T = 50.0             # alert levels from the radiometric reading
CRIT_T = 70.0
DET_THRESHOLD = 0.35      # detection confidence threshold
DEBOUNCE_FRAMES = 3       # an alert must persist this many frames before firing
