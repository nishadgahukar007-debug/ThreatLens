"""Central configuration for ThreatLens."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_FOLDER = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"
MODELS_DIR = ROOT_DIR / "models"
MODEL_FILE = MODELS_DIR / "best_model.joblib"

LABEL_COL = "Attack Type"
NORMAL_LABEL = "Normal Traffic"
MAX_ROWS = 200_000  # Set to None to use every row.
CHUNK_SIZE = 200_000
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20
RANDOM_STATE = 42
MIN_ATTACK_ROWS = 30

# Threshold is selected from the validation set during training.
DEFAULT_THRESHOLD = 0.50
TARGET_RECALL = 0.95  # Used for threshold selection when feasible.

for directory in (REPORTS_DIR, MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
