"""Shared path resolution — works in source tree and in installed packages."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("APP_ROOT", Path(__file__).resolve().parents[3]))
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
