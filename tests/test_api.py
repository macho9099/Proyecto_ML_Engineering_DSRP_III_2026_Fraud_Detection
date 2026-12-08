"""Smoke tests de la API de prediccion (correr desde la raiz del repo).

    pip install -r requirements-dev.txt
    pytest
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

LEGIT_PAYMENT = {
    "step": 10,
    "type": "PAYMENT",
    "amount": 9839.64,
    "nameOrig": "C1231006815",
    "oldbalanceOrg": 170136.0,
    "newbalanceOrig": 160296.36,
    "nameDest": "M1979787155",
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
}

ACCOUNT_EMPTIED_TRANSFER = {
    "step": 401,
    "type": "TRANSFER",
    "amount": 181.0,
    "nameOrig": "C1231006815",
    "oldbalanceOrg": 181.0,
    "newbalanceOrig": 0.0,
    "nameDest": "C1666544295",
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
}


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_legit_payment_has_valid_shape():
    resp = client.post("/predict", json=LEGIT_PAYMENT)
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body["is_fraud"], bool)
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["model_version"] == "2.0.0"
    assert "errorBalanceOrig" in body["derived_features"]


def test_predict_account_emptied_transfer_has_valid_shape():
    resp = client.post("/predict", json=ACCOUNT_EMPTIED_TRANSFER)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["derived_features"]["origAccountEmptied"] == 1


def test_predict_rejects_invalid_transaction_type():
    bad_payload = {**LEGIT_PAYMENT, "type": "NOT_A_TYPE"}
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422


def test_metrics_endpoint_exposes_prometheus_text_and_counts_requests():
    before = client.get("/metrics").text
    client.post("/predict", json=LEGIT_PAYMENT)
    after = client.get("/metrics").text

    assert "prediction_requests_total" in after

    def _count(text: str) -> float:
        for line in text.splitlines():
            if line.startswith("prediction_requests_total"):
                return float(line.split()[-1])
        return 0.0

    assert _count(after) > _count(before)
