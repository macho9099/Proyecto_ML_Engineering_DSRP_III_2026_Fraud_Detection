"""Esquemas Pydantic del endpoint /predict.

Sirven a la vez como contrato de la API y como "diccionario de features"
vivo en Swagger (`/docs`): cada campo documenta su significado de negocio
(ver tambien `data/README.md` y el README principal, seccion m).
"""

from typing import Literal

from pydantic import BaseModel, Field

TransactionType = Literal["CASH-IN", "CASH-OUT", "DEBIT", "PAYMENT", "TRANSFER"]


class TransactionRequest(BaseModel):
    """Campos crudos de una transaccion PaySim, tal como llegarian de upstream."""

    step: int = Field(
        ..., ge=1, description="Unidad de tiempo de la simulacion (1 step = 1 hora).", examples=[401]
    )
    type: TransactionType = Field(
        ..., description="Tipo de transaccion.", examples=["TRANSFER"]
    )
    amount: float = Field(..., ge=0, description="Monto de la transaccion.", examples=[181.0])
    nameOrig: str = Field(
        ..., description="Cliente que origina la transaccion.", examples=["C1231006815"]
    )
    oldbalanceOrg: float = Field(
        ..., ge=0, description="Saldo del originador antes de la transaccion.", examples=[181.0]
    )
    newbalanceOrig: float = Field(
        ..., ge=0, description="Saldo del originador despues de la transaccion.", examples=[0.0]
    )
    nameDest: str = Field(
        ...,
        description="Cliente/merchant destinatario (prefijo 'M' = merchant).",
        examples=["C1666544295"],
    )
    oldbalanceDest: float = Field(
        0.0,
        ge=0,
        description="Saldo del destinatario antes de la transaccion (0 si es merchant, PaySim no lo reporta).",
        examples=[0.0],
    )
    newbalanceDest: float = Field(
        0.0,
        ge=0,
        description="Saldo del destinatario despues de la transaccion (0 si es merchant).",
        examples=[0.0],
    )


class PredictionResponse(BaseModel):
    is_fraud: bool = Field(..., description="Prediccion binaria del modelo (umbral 0.5).")
    fraud_probability: float = Field(..., ge=0, le=1, description="Probabilidad estimada de fraude.")
    model_version: str = Field(..., description="Version del modelo/entregable que sirvio la prediccion.")
    derived_features: dict = Field(
        ...,
        description=(
            "Features derivadas relevantes calculadas internamente (ver "
            "src/features.py y README seccion m), utiles para explicabilidad basica."
        ),
    )
