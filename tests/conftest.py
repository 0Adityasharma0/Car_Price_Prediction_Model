import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def pytest_collection_modifyitems(config, items):
    if not (ROOT / "artifacts" / "model.joblib").exists():
        skip = pytest.mark.skip(reason="artifacts/model.joblib missing - run `python -m src.train` first")
        for it in items:
            if "needs_model" in it.keywords:
                it.add_marker(skip)


@pytest.fixture(scope="session")
def sample_car():
    return {"brand": "Maruti", "model": "Swift", "vehicle_age": 5, "km_driven": 45000, "fuel_type": "Petrol",
            "transmission_type": "Manual", "seller_type": "Individual", "mileage": 21.2, "engine": 1197,
            "max_power": 82.0, "seats": 5}
