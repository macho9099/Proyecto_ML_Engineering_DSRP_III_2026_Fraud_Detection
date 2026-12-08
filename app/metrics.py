"""Metricas de negocio expuestas en /metrics (formato Prometheus).

Las metricas HTTP estandar (latencia/status por endpoint) las agrega
`prometheus_fastapi_instrumentator` en `app/main.py`; aqui solo van las
metricas propias del caso de uso (cuantas predicciones, cuantas de fraude).
"""

from prometheus_client import Counter, Histogram

prediction_requests_total = Counter(
    "prediction_requests_total",
    "Numero total de solicitudes de prediccion recibidas por /predict.",
)

fraud_predictions_total = Counter(
    "fraud_predictions_total",
    "Numero total de predicciones por clase.",
    labelnames=("predicted_class",),
)

prediction_latency_seconds = Histogram(
    "prediction_latency_seconds",
    "Latencia de inferencia del modelo (sin contar serializacion HTTP).",
)


def record_prediction(is_fraud: bool, latency_seconds: float) -> None:
    prediction_requests_total.inc()
    fraud_predictions_total.labels(predicted_class="fraud" if is_fraud else "legit").inc()
    prediction_latency_seconds.observe(latency_seconds)
