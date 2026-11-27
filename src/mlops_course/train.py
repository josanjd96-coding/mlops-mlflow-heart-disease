"""Entrenamiento del modelo de abandono.

Uso (desde la raíz del proyecto):

    uv run python -m mlops_course.train               # baseline
    uv run python -m mlops_course.train --busqueda    # sesión 2: GridSearchCV acotado
    APP_ENV=preprod uv run python -m mlops_course.train
"""

import argparse
import json
from datetime import datetime
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from mlops_course.config import load_config, resolve_path, tracking_uri
from mlops_course.data import load_data, split_data, x_y
from mlops_course.models import build_pipeline


def evaluate(
        model: Pipeline, 
        X: pd.DataFrame, 
        y: pd.Series, 
        umbral: float
    ) -> dict:
    """Métricas de clasificación con el umbral de decisión configurado."""
    # TODO S1: calcular la probabilidad de la clase 1 con predict_proba, aplicar el
    # umbral y devolver un dict con roc_auc, f1, precision, recall y accuracy.
    
    # 1. Probabilidad de tener enfermedad (clase 1) para cada paciente
    y_prob = model.predict_proba(X)[:,1]

    # 2. Si llega al umbral, predigo 1; si no, 0
    y_pred = (y_prob >= umbral).astype(int)

    # 3. Comparo con la realidad
    dic_metricas = {
        "roc_auc": roc_auc_score(y, y_prob),
        "f1": f1_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "accuracy": accuracy_score(y, y_pred),
    }

    # print(dic_metricas)
    return dic_metricas


def save_artifacts(model: Pipeline, metadatos: dict[str, Any], cfg: dict) -> None:
    """Guarda el pipeline (joblib) y sus metadatos (JSON) en `artifacts/`."""
    # TODO S1: crear la carpeta si no existe, guardar el modelo con joblib.dump en
    # cfg["artefactos"]["modelo"] y los metadatos con json.dump en
    # cfg["artefactos"]["metadatos"]. Usa resolve_path para las rutas.

    # Serializ
    ruta_modelo = resolve_path(cfg["artefactos"]["modelo"])
    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)

    # Serializamos modelo
    joblib.dump(model, filename=ruta_modelo)

    # Guardamos nuestros metadatos
    ruta_metadatos = resolve_path(cfg["artefactos"]["metadatos"])

    with ruta_metadatos.open('w', encoding='utf-8') as f: 
        json.dump(metadatos, f, indent=2, ensure_ascii=False)

    # print(f'Modelo en {ruta_modelo} y metadatos en {ruta_metadatos} guardados en la carpeta artifcts')
        

def search(cfg: dict, train: pd.DataFrame) -> tuple[Pipeline, dict, float]:
    """Búsqueda acotada de hiperparámetros con validación cruzada SOLO sobre train."""
    # TODO S2: crear un GridSearchCV con build_pipeline(...), param_grid,
    # cv=StratifiedKFold(..., shuffle=True, random_state=semilla) y scoring
    # tomados de cfg["busqueda"]. Ajustarlo SOLO con train y devolver
    # (best_estimator_, best_params_, best_score_).

    # Obteneemos las variables independientes y el target del conjunto de datos de entrenamiento
    X_train, y_train = x_y(train)

    # Cargamos la cfg de busqueda de hiperparámetros
    busqueda = cfg['busqueda']

    # Creamos el pipeline
    modelo = build_pipeline(cfg['modelo']['tipo'], cfg['modelo']['parametros'])

    # Cómo partir train en la validación cruzada (stratificar)
    cv = StratifiedKFold(
        n_splits = busqueda['cv'],
        shuffle = True,
        random_state = cfg['semilla']
    )

    # Creamos nuestro GridSearch
    grid_search = GridSearchCV(
        estimator = modelo,
        param_grid = busqueda['param_grid'],
        cv = cv,
        scoring = busqueda['scoring']
    )

    grid_search.fit(X_train, y_train)

    # Mostramos los resultados y los devolvemos
    # print(f'Mejor resultado de {busqueda['scoring']}: {grid_search.best_score_:.4f}')
    # print(f'Mejores hiperparametros: {grid_search.best_params_}')

    # grid_search.best_estimator_

    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_


def generar_matriz_confusion(y_true, y_pred, labels=[0,1], porcentajes=False):
    # Determinamos si la matriz de confusión se normaliza a porcentajes o no.
    if porcentajes:
        normalize = "true"
    else:
        normalize = None

    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Sano", "Enfermo"])

    # fig = Figure()
    # ax = fig.subplots()
    disp.plot(cmap=plt.cm.Blues)
    # plt.show()

    return disp


def log_to_mlflow(
    cfg: dict,
    model: Pipeline,
    params: dict,
    metricas: dict[str, float],
    X_ejemplo: pd.DataFrame,
    run_name: str,
    matriz_confusion: ConfusionMatrixDisplay,
    matriz_confusion_porcentajes: ConfusionMatrixDisplay
) -> tuple[str, str]:
    """Registra parámetros, métricas y modelo. Devuelve (versión registrada, run_id)."""
    
    # Indicamos cual es la DDBB para MLFlow
    mlflow.set_tracking_uri(tracking_uri(cfg))

    # Seteamos el experimiento (Proyecto, caso de uso....)
    # Sobre el que vamos a trabajar
    mlflow.set_experiment(cfg['mlflow']['experimento'])

    # Hacemos log del modelo que acabamos de entrenar
    with mlflow.start_run(run_name=run_name) as run:
        # Hiperparametros y otros calores de configuración
        mlflow.log_params(params)
        mlflow.log_param('umbral', cfg['modelo']['umbral'])

        # Guardamos las metricas
        mlflow.log_metrics(metricas)

        # Guardamos nuestro fichero configuracion (cfg)
        mlflow.log_dict(cfg, 'config.yaml')

        # Registrar gráfico (mattriz) en MLFlow
        # Absoluta
        ruta_imagenes = resolve_path('artifacts/matriz_confusion.png')
        # print(f'Guardamos la matriz')
        ruta_imagenes.parent.mkdir(parents=True, exist_ok=True)
        matriz_confusion.figure_.savefig(ruta_imagenes)
        mlflow.log_figure(matriz_confusion.figure_, 'graficos/matriz_confusion.png')

        # Relativa (%)
        ruta_imagenes = resolve_path('artifacts/matriz_confusion_%.png')
        matriz_confusion_porcentajes.figure_.savefig(ruta_imagenes)
        mlflow.log_figure(matriz_confusion_porcentajes.figure_, 'graficos/matriz_confusion_%.png')

        # Guardamos el modleo en MLflow
        model_info = mlflow.sklearn.log_model(
            model,
            name='model', 
            input_example=X_ejemplo, 
            registered_model_name=cfg["mlflow"]['modelo_registrado'],
            serialization_format="cloudpickle"
        )

        # Guardamos una foto de los datos
        mlflow.log_table(X_ejemplo, 'datos/heart_disease.parquet')

        # Guardamos una foto de los datos en CSV
        texto_csv = X_ejemplo.to_csv(index=False)
        mlflow.log_text(texto_csv, 'datos/ejemplo.csv')

        # Etiquetamos la ejecución
        mlflow.set_tags({
            'entorno' : cfg['entorno'],
            'tipo' : cfg["modelo"]['tipo']
        })

        # Obtener el run_id
        run_id = run.info.run_id
        version = model_info.registered_model_version
    
    return version, run_id


def main() -> None:

    # print('Comienza el train main()')
    # Generar los argumentos que reibirá nuestro script
    parser = argparse.ArgumentParser(description="Entrena el modelo de enfermedades")
    parser.add_argument("--entorno", default=None, help="dev | preprod (o APP_ENV)")
    parser.add_argument("--busqueda", action="store_true", help="GridSearchCV acotado")
    args = parser.parse_args()

    # Cargar la configuración (.yaml)
    cfg = load_config(args.entorno)
    # print(f'Entorno: {cfg['entorno']}')
    # print(f'Semilla: {cfg['semilla']}')

    df = load_data(resolve_path(cfg["datos"]["ruta"]), es_entrenamiento=True)
    # print('df cargado:')
    # print(df)

    train, test = split_data(
        df, cfg["datos"]["test_size"], cfg["semilla"]
    )
    # print(f'Ta tengo el train: {len(train)} fila y el test: {len(test)} fila' )

    X_train, y_train = x_y(train)
    # print(f'Var dependientes: {len(X_train)}')
    # print(f'Var Independientes: {len(y_train)}')
    umbral = cfg["modelo"]["umbral"]

    if args.busqueda:
        model, params, cv_score = search(cfg, train)
        run_name = "busqueda-grid-disease"
    else:
        model = build_pipeline(cfg["modelo"]["tipo"], cfg["modelo"]["parametros"])
        model.fit(X_train, y_train)
        # print(model)
        params = cfg["modelo"]["parametros"]
        run_name = "baseline_disease_271125"
        cv_score = None

    # El test se mira una vez, con el modelo ya elegido; no se usa para seleccionar.
    metricas = {f"test_{k}": v for k, v in evaluate(model, *x_y(test), umbral).items()}
    # print(f'Metricas lista: {metricas}')
    
    if cv_score is not None:
        metricas["cv_mejor_score"] = cv_score
    # for nombre, valor in metricas.items():
    #     print(f"  {nombre}: {valor:.4f}")

    # Obtenemos el conjunto de datos de test separados en X e y
    X_test, y_test = x_y(test)

    # Prededimos con el conjunto de datos de validacion
    y_test_pred = (model.predict_proba(X_test)[:,1] >= umbral).astype(int)

    # Obtenemos nuestra matiz de confusion del modelo ganador
    matriz_confusion = generar_matriz_confusion(y_test, y_test_pred)
    matriz_confusion_porcentajes = generar_matriz_confusion(y_test, y_test_pred, porcentajes=True)
    # print(matriz_confusion)

    version, run_id = log_to_mlflow(
            cfg,
            model,
            params,
            metricas,
            X_train.head(5),
            run_name,
            matriz_confusion,
            matriz_confusion_porcentajes
        )

    metadatos = {
        "model_version": version,
        "mlflow_run_id": run_id,
        "run_name": run_name,
        "tipo": cfg["modelo"]["tipo"],
        "parametros": params,
        "umbral": umbral,
        "entorno": cfg["entorno"],
        "entrenado_en": datetime.now().isoformat(timespec="seconds"),
        "metricas": metricas,
    }

    save_artifacts(model, metadatos, cfg)

    # TODO S2: recargar el artefacto con joblib.load y comprobar con np.allclose
    # que predict_proba sobre validación coincide con el modelo en memoria.

    # experimento = mlflow.get_experiment_by_name(cfg['mlflow']['experimento'])
    # mlflow.get_run(run_id)

    # joblib.load()



if __name__ == "__main__":
    main()
