"""Pre-registered constants for the HOFAR hypothesis test (doc 18 §2-§9).

Frozen 2026-10-24 before any data was generated. Do not edit values after results exist;
a wish to change one is a STOP condition (doc 18 §6.5).
"""
import os

# ---- scene (doc 18 §3) ----
H = W = 64                 # frame size
T = 20                     # frames per sequence
DIG = 28                   # MNIST digit size
MAXPOS = float(H - DIG)    # top-left position range [0, 36]
SPEED = (2.0, 5.0)         # px/frame, uniform
P_TWO_DIGITS = 0.5
FRONT_ALPHA_GAIN = 2.0     # front alpha = min(1, 2 * intensity)

# ---- fakes ----
TSTAR = (6, 14)            # event frame t* ~ U{6..14} (inclusive)
TELEPORT_PX = (8.0, 16.0)
VCHANGE_FACTOR = (0.5, 2.0)
VCHANGE_SPEED_CLIP = (2.0, 5.0)   # D5
VCHANGE_MIN_DELTA = 0.5           # D5
VCHANGE_ROT_DEG = (45.0, 135.0)
VCHANGE_WALL_PX = 4.0
JITTER_SIGMA = 1.5
WRONG_REFL_TMIN = 5
WRONG_REFL_MIN_DEG = 40.0

# ---- hard negatives ----
OCC_HIDDEN = 0.6
OCC_FRAMES = 2
PAN_SPEED = (1.0, 3.0)

# ---- set sizes ----
N_TEST = 1000
N_VAL_FAKE = 250           # per fake type (D4)
N_VAL_REAL = 512

# ---- RNG roots (fixed) ----
TEST_SEED = 20261024
VAL_SEED = 20261025
TRAIN_SEED = 20261026
MODEL_SEEDS = (0, 1, 2)

# ---- model / training (doc 18 §4) ----
ENC_CH = (16, 32)
HID = 32
BATCH = 32
LR = 1e-3
STEPS = 6000
CHUNK_SECONDS = 480        # 8 min time guard per run (process rule, 2026-10-24)
VAL_EVERY = 500

# ---- scoring (doc 18 §5) ----
WIN = (3, 19)              # inclusive frame window for per-frame scores

# ---- criteria (doc 18 §2) ----
AUC_PASS = 0.90
AUC_FAIL = 0.75
FAR_MAX = 0.10
TAU_CATCH = 0.90           # tau = 10th percentile of pooled val-fake S1-max (D4)
GT_RATIO = 0.7             # Gate G-T: val MSE <= 0.7 x copy-last MSE
N_BOOT = 1000              # D8

# ---- post-hoc follow-ups (doc 18 §11, fixed 2026-10-25 before any follow-up ran) ----
FRESH_TEST_SEED = 20261101          # F1-F2: fresh test set, same generator and sizes
BIG_ENC_CH = (32, 64)               # F2: 4x model
BIG_HID = 64
F2_MIN_STEPS = 6000
F2_MAX_STEPS = 12000
F2_PATIENCE = 4                     # validations without >= 1% relative improvement of the best
F2_MIN_REL_IMPROVE = 0.01
TEX_WORLD = 160                     # F3 (D6, D11): textured world; camera 64x64 starts at (48, 48)
TEX_SIGMA = 4.0
TEX_MAX = 0.2
TEX_SEED = 20261027
TEX_CAM0 = (TEX_WORLD - H) // 2

# ---- paths ----
MNIST_DIR = "/opt/data/MNIST/raw"
WORK = os.path.expanduser("~/hofar-work")
DATA_DIR = os.path.join(WORK, "data")
CKPT_DIR = os.path.join(WORK, "ckpt")
SCORE_DIR = os.path.join(WORK, "scores")
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
WEIGHTS = os.path.join(RESULTS, "weights")

FAKES = ("teleport", "vchange", "jitter", "wrongrefl")
HARDNEGS = ("occlusion", "cut", "pan")
