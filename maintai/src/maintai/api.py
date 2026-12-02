"""FastAPI service. Model is loaded once at startup; the API never retrains.

Run:  uvicorn maintai.api:app --app-dir src --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from . import config as C
from .predict import InputValidationError, Predictor

log = logging.getLogger("maintai.api")
B = C.INPUT_BOUNDS


class PredictRequest(BaseModel):
    """Exactly the six approved prediction-time inputs. Unknown / outcome fields are rejected (422)."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "type": "M", "air_temperature_k": 300.1, "process_temperature_k": 310.2,
        "rotational_speed_rpm": 1500, "torque_nm": 40.0, "tool_wear_min": 100}})
    type: Literal["L", "M", "H"]
    air_temperature_k: float = Field(..., gt=B["Air temperature [K]"][0], le=B["Air temperature [K]"][1], allow_inf_nan=False)
    process_temperature_k: float = Field(..., gt=B["Process temperature [K]"][0], le=B["Process temperature [K]"][1], allow_inf_nan=False)
    rotational_speed_rpm: float = Field(..., gt=0, le=B["Rotational speed [rpm]"][1], allow_inf_nan=False)
    torque_nm: float = Field(..., gt=0, le=B["Torque [Nm]"][1], allow_inf_nan=False)
    tool_wear_min: float = Field(..., ge=0, le=B["Tool wear [min]"][1], allow_inf_nan=False)


class PredictResponse(BaseModel):
    failure_probability: float
    predicted_failure: bool
    threshold: float
    risk_band: Literal["Low", "Elevated", "High"]
    warnings: list[str]


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[PredictRequest] = Field(..., min_length=1, max_length=C.MAX_BATCH)


class BatchResponse(BaseModel):
    n: int
    predictions: list[PredictResponse]


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.predictor = Predictor.load()
        log.info("model loaded: %s", app.state.predictor.meta.get("model_name"))
    except Exception as e:  # noqa: BLE001
        app.state.predictor = None
        app.state.load_error = str(e)
        log.error("model failed to load: %s", e)
    yield


app = FastAPI(title="MaintAI Predictive Maintenance API", version="1.0.0", lifespan=lifespan,
              description="Predicts the AI4I-2020 binary machine-failure label. Not a remaining-useful-life forecast.")


def _pred(request: Request) -> Predictor:
    p = request.app.state.predictor
    if p is None:
        raise HTTPException(503, detail=f"model not loaded: {getattr(request.app.state, 'load_error', 'unknown')}")
    return p


@app.get("/health")
def health(request: Request):
    ok = request.app.state.predictor is not None
    return {"status": "ok" if ok else "degraded", "model_loaded": ok}


@app.get("/model-info")
def model_info(request: Request):
    return _pred(request).info()


def _to_record(r: PredictRequest) -> dict:
    return r.model_dump()


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request):
    try:
        return _pred(request).predict_one(_to_record(req))
    except InputValidationError as e:
        raise HTTPException(422, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest, request: Request):
    try:
        out = _pred(request).predict_records([_to_record(r) for r in req.records])
    except InputValidationError as e:
        raise HTTPException(422, detail=str(e))
    return {"n": len(out), "predictions": out}
