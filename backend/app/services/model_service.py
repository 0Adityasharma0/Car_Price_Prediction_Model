"""Loads the trained pipeline exactly once per process and exposes it to the API."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:  # make `src` importable when started from backend/ or repo root
    sys.path.insert(0, str(ROOT))

from src.predict import CarPricePredictor, InputError  # noqa: E402

ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", ROOT / "artifacts"))

_predictor: CarPricePredictor | None = None
_analytics: dict | None = None


def get_predictor() -> CarPricePredictor:
    global _predictor
    if _predictor is None:
        _predictor = CarPricePredictor(ARTIFACT_DIR)
    return _predictor


def get_analytics() -> dict:
    global _analytics
    if _analytics is None:
        _analytics = json.loads((ARTIFACT_DIR / "analytics.json").read_text())
    return _analytics


__all__ = ["get_predictor", "get_analytics", "InputError"]
