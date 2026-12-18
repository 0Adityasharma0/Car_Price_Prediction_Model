from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class CarInput(BaseModel):
    """Request body for POST /predict. Ranges mirror artifacts/model_metadata.json -> input_schema.

    Optional specs (mileage, engine, max_power, seats) are filled from the selected
    model's typical values when omitted.
    """

    model_config = ConfigDict(extra="ignore", protected_namespaces=(),
                              json_schema_extra={"example": {
                                  "brand": "Hyundai", "model": "Creta", "vehicle_age": 3, "km_driven": 30000,
                                  "fuel_type": "Diesel", "transmission_type": "Automatic", "seller_type": "Dealer",
                                  "mileage": 18.5, "engine": 1493, "max_power": 113.4, "seats": 5}})

    brand: str = Field(..., min_length=1, max_length=40)
    model: Optional[str] = Field(None, max_length=60)
    seller_type: str = Field(..., max_length=30)
    fuel_type: str = Field(..., max_length=20)
    transmission_type: str = Field(..., max_length=20)
    vehicle_age: int = Field(..., ge=0, le=30, description="Years since manufacture")
    km_driven: float = Field(..., ge=0, le=1_000_000)
    mileage: Optional[float] = Field(None, ge=3, le=40, description="kmpl (km/kg for CNG)")
    engine: Optional[float] = Field(None, ge=600, le=7000, description="cc")
    max_power: Optional[float] = Field(None, ge=30, le=700, description="bhp")
    seats: Optional[int] = Field(None, ge=2, le=10)


class Interval(BaseModel):
    low: float
    high: float
    level: float
    method: str
    validated_test_coverage: float


class Factor(BaseModel):
    feature: str
    label: str
    value: object | None = None
    log_contribution: float
    effect_pct: float
    direction: str


class PredictionOut(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    price: float
    price_exact: float
    currency: str
    interval: Interval
    factors: list[Factor]
    baseline_price: Optional[float]
    inputs_used: dict
    warnings: list[str]
    model_version: str
    model_name: str
