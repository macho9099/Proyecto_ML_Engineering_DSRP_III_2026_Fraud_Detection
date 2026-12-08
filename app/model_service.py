"""Carga del modelo campeon y logica de inferencia para la API.

Reutiliza la misma logica de feature engineering que los notebooks
(`src/features.py`) para que la API nunca "sirva" con reglas distintas a las
usadas en entrenamiento.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

from src.config import MODEL_PATH
from src.features import build_dummies, engineer_features

MODEL_VERSION = "2.0.0"


class FraudModelService:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        payload = joblib.load(model_path)
        self.model = payload["model"]
        self.feature_order: list[str] = payload["features"]

    def _build_features(self, raw: dict) -> pd.DataFrame:
        df = pd.DataFrame([raw])
        df = engineer_features(df)
        df = build_dummies(df)
        # Reindexa al orden/columnas de entrenamiento: dummies de tipos que no
        # aparecen en esta sola transaccion (p.ej. una sola fila no genera las
        # 5 columnas type_*) se completan en 0.
        return df.reindex(columns=self.feature_order, fill_value=0)

    def predict(self, raw: dict) -> dict:
        features_df = self._build_features(raw)
        proba = float(self.model.predict_proba(features_df)[0, 1])
        derived = {
            col: float(features_df.iloc[0][col])
            for col in ("errorBalanceOrig", "errorBalanceDest", "amountToOldBalanceOrgRatio")
            if col in features_df.columns
        }
        derived["origAccountEmptied"] = int(features_df.iloc[0].get("origAccountEmptied", 0))
        derived["isDestMerchant"] = int(features_df.iloc[0].get("isDestMerchant", 0))
        return {
            "is_fraud": proba >= 0.5,
            "fraud_probability": proba,
            "model_version": MODEL_VERSION,
            "derived_features": derived,
        }


_service: FraudModelService | None = None


def get_service() -> FraudModelService:
    global _service
    if _service is None:
        _service = FraudModelService()
    return _service
