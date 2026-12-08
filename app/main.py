"""API de prediccion de fraude (PaySim) — servida con FastAPI.

Ejecutar localmente desde la raiz del repo:

    uvicorn app.main:app --reload

Docs interactivas (sirven como diccionario de features vivo): /docs
Metricas Prometheus: /metrics
"""

import time

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from prometheus_fastapi_instrumentator import Instrumentator

from app.metrics import record_prediction
from app.model_service import get_service
from app.schemas import PredictionResponse, TransactionRequest

app = FastAPI(
    title="Fraud Detection API — PaySim",
    description=(
        "Sirve el modelo campeon (XGBoost) entrenado en "
        "notebooks/2.0-entrenamiento-modelo.ipynb para clasificar "
        "transacciones de dinero movil como fraudulentas o legitimas."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Metricas HTTP estandar (latencia/status/path) expuestas tambien en /metrics.
Instrumentator().instrument(app)


@app.get("/health", tags=["ops"])
def health() -> dict:
    """Liveness/readiness check (usado por Docker/Render)."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(transaction: TransactionRequest) -> PredictionResponse:
    """Clasifica una transaccion como fraudulenta (1) o legitima (0)."""
    start = time.perf_counter()
    result = get_service().predict(transaction.model_dump())
    record_prediction(result["is_fraud"], time.perf_counter() - start)
    return PredictionResponse(**result)


@app.get("/metrics", tags=["ops"])
def metrics() -> Response:
    """Metricas en formato texto de Prometheus (negocio + HTTP)."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
