"""Shared configuration for model training and inference."""

from pathlib import Path

LABELS = ["negative", "neutral", "positive"]
MODEL_DIR = Path("models")
BEST_MODEL_FILE = MODEL_DIR / "best_model.json"
METRICS_FILE = MODEL_DIR / "metrics.json"