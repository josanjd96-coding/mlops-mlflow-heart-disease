"""Contrato de entrada/salida del servicio de predicción.

Lo comparten la API (valida la entrada y la respuesta) y la interfaz Streamlit
(valida la respuesta recibida). Solo depende de Pydantic: la UI no necesita
importar scikit-learn ni cargar el modelo.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Paciente(BaseModel):
    """Una fila de entrada: las 13 features del modelo."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "age": 59, "sex": 1, "cp": 4, "trestbps": 138, "chol": 271,
                    "fbs": 0, "restecg": 2, "thalach": 182, "exang": 0,
                    "oldpeak": 0.0, "slope": 1, "ca": 0, "thal": 3,
                }
            ]
        },
    )

    age: int = Field(ge=18, le=100, description="Edad en años")
    trestbps: int = Field(ge=80, le=220, description="Presión arterial en reposo (mm Hg)")
    chol: int = Field(ge=100, le=600, description="Colesterol sérico (mg/dl)")
    thalach: int = Field(ge=60, le=220, description="Frecuencia cardiaca máxima")
    oldpeak: float = Field(ge=0, le=7, allow_inf_nan=False, description="Depresión ST")
    
    sex: Literal[0, 1]
    cp: Literal[1, 2, 3, 4]
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    exang: Literal[0, 1]
    slope: Literal[1, 2, 3]

    ca: Literal[0, 1, 2, 3] | None = None
    thal: Literal[3, 6, 7] | None = None


class Prediccion(BaseModel):
    """Respuesta de POST /predict."""

    enfermedad: Literal[0, 1]
    probabilidad: float = Field(ge=0, le=1, allow_inf_nan=False)
    umbral: float = Field(ge=0, le=1, allow_inf_nan=False)
    model_version: str = Field(min_length=1)
