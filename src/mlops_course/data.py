"""Carga, validación y partición de datos del caso de abandono (churn)."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

NUMERICAS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURES = NUMERICAS + CATEGORICAS
TARGET = "target"

CATEGORIAS = {
    "sex": [0, 1],
    "cp": [1, 2, 3, 4],
    "fbs": [0, 1],
    "restecg": [0, 1, 2],
    "exang": [0, 1],
    "slope": [1, 2, 3],
    "ca": [0, 1, 2, 3],
    "thal": [3, 6, 7],
}


def load_data(ruta: str | Path, es_entrenamiento: bool = True) -> pd.DataFrame:
    """Lee el CSV y comprueba que contiene las columnas esperadas."""

    df = pd.read_csv(ruta)

    if es_entrenamiento:
        columnas_esperadas = FEATURES + [TARGET]
    else:
        columnas_esperadas = FEATURES

    columnas_faltantes = []
    
    for columna in columnas_esperadas: 
        if columna not in df.columns:
            columnas_faltantes.append(columna)
    
    if columnas_faltantes:
        raise ValueError(f"Faltan columnas en {ruta}: {columnas_faltantes}")

    return df


def split_data(
        
    df: pd.DataFrame, test_size: float, semilla: int

) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partición reproducible y estratificada en train / validación / test.
    `val_size` es la fracción de lo que queda tras separar test.
    """
    # TODO S1: usar train_test_split una veces (test solo, aqui no tenemos validación),
    # estratificando por TARGET y fijando random_state=semilla.

    train, test = train_test_split(
        df, 
        test_size=test_size, 
        stratify=df[TARGET], 
        random_state=semilla
    )

    return train, test


def x_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa features y target."""

    X = df[FEATURES]
    y = df[TARGET]

    return X, y
