"""Interfaz Streamlit: formulario que consume la API por HTTP.

La UI NO carga el modelo ni calcula predicciones: envía la fila a POST /predict
y muestra lo que devuelve la API (probabilidad, clase, umbral y versión).

Arranque (con la API ya levantada, en otra terminal):

    uv run streamlit run src/mlops_course/ui.py --server.address 127.0.0.1 \
        --server.port 8501

`API_URL` permite apuntar a otra dirección (por defecto http://127.0.0.1:8000).
"""

import os

import requests
import streamlit as st
from pydantic import ValidationError

from mlops_course.schemas import Prediccion

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = (3, 15)  # (conexión, lectura) en segundos

st.set_page_config(page_title="Predicción de enfermedad cardiaca", page_icon="❤️")
st.title("Predicción de enfermedad cardiaca")

st.caption(f"API: {API_URL}")

# st.form evita llamar a la API con cada cambio de widget: solo al pulsar el botón.
# with st.form("cliente"):

#     antiguedad = st.number_input(
#         "Antigüedad (meses)", min_value=0, max_value=120, value=12
#     )

#     cuota = st.number_input(
#         "Cuota mensual (€)", min_value=0.01, max_value=500.0, value=70.35
#     )

#     contrato = st.selectbox("Tipo de contrato", ["mensual", "anual", "bianual"])
#     internet = st.selectbox("Tipo de internet", ["dsl", "fibra", "sin_internet"])
#     pago = st.selectbox(
#         "Método de pago",
#         ["cheque_electronico", "cheque_postal", "transferencia", "tarjeta"],
#     )

#     enviado = st.form_submit_button("Predecir")

# Traducción número -> texto, solo para mostrar en pantalla
NOMBRES_SEX = {0: "Mujer", 1: "Hombre"}
NOMBRES_CP = {1: "Angina típica", 2: "Angina atípica", 3: "Dolor no anginoso", 4: "Asintomático"}
NOMBRES_SI_NO = {0: "No", 1: "Sí"}
NOMBRES_RESTECG = {0: "Normal", 1: "Anomalía ST-T", 2: "Hipertrofia ventricular"}
NOMBRES_SLOPE = {1: "Ascendente", 2: "Plana", 3: "Descendente"}
NOMBRES_CA = {None: "Desconocido", 0: "0", 1: "1", 2: "2", 3: "3"}
NOMBRES_THAL = {None: "Desconocido", 3: "Normal", 6: "Defecto fijo", 7: "Defecto reversible"}


# st.form evita llamar a la API con cada cambio de widget: solo al pulsar el botón.
with st.form("paciente"):

    # Numéricas: mismos límites que en schemas.py
    age = st.number_input("Edad (años)", min_value=18, max_value=100, value=59)
    trestbps = st.number_input("Presión arterial en reposo (mm Hg)", min_value=80, max_value=220, value=138)
    chol = st.number_input("Colesterol (mg/dl)", min_value=100, max_value=600, value=271)
    thalach = st.number_input("Frecuencia cardiaca máxima", min_value=60, max_value=220, value=182)
    oldpeak = st.number_input("Depresión ST (oldpeak)", min_value=0.0, max_value=7.0, value=0.0, step=0.1)

    # Categóricas: se guarda el número, se muestra el texto del diccionario
    sex = st.selectbox("Sexo", options=[0, 1], index=1, format_func=NOMBRES_SEX.get)
    cp = st.selectbox("Tipo de dolor torácico", options=[1, 2, 3, 4], index=3, format_func=NOMBRES_CP.get)
    fbs = st.selectbox("Glucosa en ayunas > 120 mg/dl", options=[0, 1], format_func=NOMBRES_SI_NO.get)
    restecg = st.selectbox("Electrocardiograma en reposo", options=[0, 1, 2], index=2, format_func=NOMBRES_RESTECG.get)
    exang = st.selectbox("Angina inducida por ejercicio", options=[0, 1], format_func=NOMBRES_SI_NO.get)
    slope = st.selectbox("Pendiente del ST", options=[1, 2, 3], format_func=NOMBRES_SLOPE.get)
    ca = st.selectbox("Nº de vasos principales (ca)", options=[None, 0, 1, 2, 3], index=1, format_func=NOMBRES_CA.get)
    thal = st.selectbox("Talasemia (thal)", options=[None, 3, 6, 7], index=1, format_func=NOMBRES_THAL.get)

    enviado = st.form_submit_button("Predecir")

if enviado:
        # Los 13 campos, con los MISMOS nombres que la clase Paciente de schemas.py
    payload = {
        "age": int(age),
        "sex": sex,
        "cp": cp,
        "trestbps": int(trestbps),
        "chol": int(chol),
        "fbs": fbs,
        "restecg": restecg,
        "thalach": int(thalach),
        "exang": exang,
        "oldpeak": float(oldpeak),
        "slope": slope,
        "ca": ca,
        "thal": thal,
    }


    # HECHO CON IA ENTERO
    
    # 1. Enviamos el paciente a la API y separamos cada tipo de error
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=TIMEOUT)
        response.raise_for_status()
    except requests.Timeout:
        st.error("La API tardó demasiado en responder.")
        st.stop()
    except requests.ConnectionError:
        st.error(f"No se pudo conectar con la API en {API_URL}. ¿Está arrancada?")
        st.stop()
    except requests.HTTPError:
        if response.status_code == 422:
            st.error("Datos no válidos según el contrato de la API.")
            st.json(response.json())
        else:
            st.error(f"Error de la API ({response.status_code}): {response.text}")
        st.stop()
    except requests.RequestException as e:
        st.error(f"Error inesperado al llamar a la API: {e}")
        st.stop()

    # 2. Comprobamos que la respuesta cumple el contrato de salida (Prediccion)
    try:
        prediccion = Prediccion.model_validate(response.json())
    except (ValueError, ValidationError) as e:
        st.error(f"La API devolvió una respuesta no válida: {e}")
        st.stop()

    # 3. Mostramos el resultado
    st.metric("Probabilidad de enfermedad", f"{prediccion.probabilidad:.1%}")
    st.progress(prediccion.probabilidad)
    if prediccion.enfermedad == 1:
        st.error("Predicción: ENFERMO (riesgo de enfermedad cardiaca)")
    else:
        st.success("Predicción: SANO")
    st.caption(f"Umbral: {prediccion.umbral} · Versión del modelo: {prediccion.model_version}")
