# Imagen de servicio de la API de prediccion de fraude (PaySim).
# Solo incluye lo necesario para servir /predict: src/ (feature engineering
# compartida) + app/ (API FastAPI + modelo .pkl). Notebooks, data/raw y
# dependencias de EDA/interpretabilidad quedan fuera (ver .dockerignore).
FROM python:3.11-slim

WORKDIR /srv

COPY app/requirements.txt ./app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt

COPY src/ ./src/
COPY app/ ./app/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
