"""API de predicción con FastAPI.

Arranque (desde la raíz del proyecto):

    uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000

Documentación interactiva: http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException

from mlops_course.config import load_config
from mlops_course.predict import load_model, predict_df
from mlops_course.schemas import Paciente, Prediccion

estado: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga el modelo UNA vez al arrancar, no en cada petición."""
    # TODO S3: cargar la configuración y el modelo (load_model) y guardar en
    # `estado` el modelo, el umbral y la model_version de los metadatos.
    
    cfg = load_config()
    modelo, metadatos = load_model(cfg)

    estado["modelo"] = modelo
    estado["umbral"] = cfg["modelo"]["umbral"]
    estado["model_version"] = str(metadatos["model_version"])

    # print(estado)
    
    yield
    estado.clear()


app = FastAPI(title="API de deteccion de heart diseases", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    """Comprobación de vida: indica si hay modelo cargado y su versión."""
    return {"status": "ok", "model_version": estado.get("model_version")}


@app.post("/predict", response_model=Prediccion)
def predict(paciente: Paciente) -> Prediccion:
    
    """Predice la probabilidad de enfermedad cardiaca de un paciente.

    Devuelve la probabilidad, la clase (0 = sano, 1 = enfermo) con el umbral
    configurado y la versión del modelo. Si la entrada no cumple el contrato,
    FastAPI responde 422; si no hay modelo cargado, 503.
    """

    # TODO S3: devolver 503 si no hay modelo; convertir `cliente` en un DataFrame
    # de una fila (cliente.model_dump()), usar predict_df con el umbral de
    # `estado` y devolver un objeto Prediccion con abandona, probabilidad,
    # umbral y model_version.

    if "modelo" not in estado:
        raise HTTPException(status_code=503, detail="Modelo no cargado")

    df_paciente = pd.DataFrame([paciente.model_dump()])
    df_prediccion = predict_df(estado["modelo"], df_paciente, estado["umbral"])

    resultado = Prediccion(
        enfermedad = int(df_prediccion['enfermedad'].iloc[0]),
        probabilidad = float(df_prediccion['probabilidad'].iloc[0]),
        umbral = float(estado['umbral']),
        model_version = str(estado["model_version"])
    )

    return resultado
