from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.lab6.registry import registry
from src.lab6.schemas import HealthResponse, PredictResponse, WineFeatures
from src.lab7.parallel import available_workers, predict_batch


@asynccontextmanager
async def lifespan(app):
    registry.bootstrap()
    yield


app = FastAPI(
    title="Wine Model Service",
    version="1.1.0",
    description="ЛР6–7: API классификации Wine, пакетный параллельный инференс и мониторинг дрейфа.",
    lifespan=lifespan,
)


class BatchPredictRequest(BaseModel):
    items: list[WineFeatures] = Field(min_length=1, max_length=1000)
    n_jobs: int | None = Field(default=None, ge=1)


class PromoteRequest(BaseModel):
    version: str = Field(min_length=1)
    reason: str = Field(default="Плановое продвижение пробной версии", max_length=500)


class SwitchResponse(BaseModel):
    previous_version: str | None
    active_version: str
    status: str


@app.middleware("http")
async def count_predictions(request, call_next):
    response = await call_next(request)
    if request.url.path in {"/predict", "/predict/batch"}:
        registry.record_request(failed=response.status_code >= 400)
    return response


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        active_version=registry.active_version,
        requests_total=registry.request_total,
        requests_failed=registry.request_failed,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: WineFeatures):
    model, version, model_hash = registry.snapshot()
    row = payload.as_model_row()
    prediction = int(model.predict(pd.DataFrame([row]))[0])
    return PredictResponse(
        prediction=prediction,
        model_version=version,
        model_hash=model_hash,
        status="success",
    )


@app.post("/predict/batch")
def predict_batch_endpoint(payload: BatchPredictRequest):
    workers = available_workers(payload.n_jobs)
    predictions = predict_batch(payload.items, n_jobs=workers)
    _, version, model_hash = registry.snapshot()
    return {
        "predictions": predictions,
        "count": len(predictions),
        "n_jobs": workers,
        "model_version": version,
        "model_hash": model_hash,
        "status": "success",
    }


@app.get("/metrics")
def metrics():
    total = registry.request_total
    failed = registry.request_failed
    return {
        "requests_total": total,
        "requests_failed": failed,
        "requests_succeeded": total - failed,
        "success_ratio": (total - failed) / total if total else 1.0,
        "active_version": registry.active_version,
        "versions_count": len(registry.models),
    }


@app.get("/models")
def models():
    return {
        "active_version": registry.active_version,
        "versions": registry.list_versions(),
        "history": registry.history,
    }


@app.post("/promote", response_model=SwitchResponse)
def promote(payload: PromoteRequest):
    try:
        old, new = registry.promote(payload.version, payload.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return SwitchResponse(previous_version=old, active_version=new, status="promoted")


@app.post("/rollback", response_model=SwitchResponse)
def rollback():
    try:
        old, new = registry.rollback()
    except KeyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return SwitchResponse(
        previous_version=old, active_version=new, status="rolled_back"
    )
