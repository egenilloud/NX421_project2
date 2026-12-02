"""Project-wide settings. Change paths/constants here, not in notebooks."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB1_DIR = DATA_DIR / "DB1"
DB8_DIR = DATA_DIR / "DB8"
DOWNLOAD_DIR = DATA_DIR / "downloads"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
CACHE_DIR = RESULTS_DIR / "cache"

# Reproducibility
SEED = 42
