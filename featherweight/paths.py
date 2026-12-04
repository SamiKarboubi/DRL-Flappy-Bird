"""Absolute paths, so the project runs from any working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
MODELS = ROOT / "models"
RUNS = ROOT / "runs"
HIGHSCORES = ROOT / "highscores.json"
