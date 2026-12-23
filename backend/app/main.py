"""FastAPI service for the used-car price model.

Run locally (from the repository root):
    uvicorn backend.app.main:app --reload --port 8000
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .schemas import CarInput, PredictionOut
from .services.model_service import InputError, get_analytics, get_predictor

log = logging.getLogger("carprice")

# Comma-separated list of allowed frontend origins, e.g. "https://carprice.vercel.app".
ALLOWED_ORIGINS = [o.strip() for o in os.getenv(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173").split(",") if o.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    p = get_predictor()  # load the model once at startup, not per request
    get_analytics()
    log.info("Loaded %s v%s", p.metadata["final_model"], p.metadata["model_version"])
    yield


app = FastAPI(title="AutoValuate - Used Car Price API", version="2.0.0", lifespan=lifespan,
              description="Estimates the resale price of a used car in India (CarDekho data).")
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type"], allow_credentials=False)


@app.exception_handler(InputError)
async def input_error_handler(_: Request, exc: InputError):
    return JSONResponse(status_code=422, content={"detail": "Invalid input", "errors": exc.errors})


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(p) for p in e["loc"] if p != "body") or "body", "message": e["msg"]}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "Invalid input", "errors": errors})


@app.get("/")
def root():
    return {"service": "AutoValuate API", "docs": "/docs", "endpoints": ["/health", "/metadata", "/options",
                                                                         "/analytics", "/predict"]}


@app.get("/health")
def health():
    p = get_predictor()
    return {"status": "ok", "model_loaded": True, "model_version": p.metadata["model_version"]}


@app.get("/metadata")
def metadata():
    m = get_predictor().metadata
    return {k: m[k] for k in ("model_version", "trained_at", "final_model", "best_params", "objective",
                              "target_transform", "smearing", "features", "input_schema", "training_ranges",
                              "interval", "metrics", "data", "selection_rule", "versions")}


@app.get("/options")
def options():
    p = get_predictor()
    return {**p.options, "input_schema": p.schema}


@app.get("/analytics")
def analytics():
    return get_analytics()


@app.post("/predict", response_model=PredictionOut)
def predict(car: CarInput):
    return get_predictor().predict(car.model_dump())
