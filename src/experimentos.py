"""Experimento completo: versiones × folds × métodos × rejilla.

En cada fold y método se entrena con train cada valor de la rejilla, se elige el de
mejor F1 macro en val y ese mismo modelo (entrenado solo con train) se evalúa en test.
Guarda en results/: busqueda.csv (val, todas las configuraciones), resultados.csv
(test, configuración elegida) y predicciones.csv (test, una fila por canción).
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from utils import cargar_folds, estandarizar
from bayes.naive_bayes import NaiveBayes
from bayes.mle import MLE
from no_parametrico.parzen import Parzen
from no_parametrico.knn_densidad import KnDensidad
from no_parametrico.histograma import Histograma
from no_parametrico.knn import KNN

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

VERSIONES = ["balanced", "imbalanced"]

# (nombre, clase, hiperparámetro, rejilla). [None] = sin hiperparámetro: se prueba una vez.
METODOS = [
    ("naive_bayes", NaiveBayes, None, [None]),
    ("mle", MLE, "lam", [0, 1e-4, 1e-3, 1e-2, 1e-1, 1]),
    ("parzen", Parzen, "h", [0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5]),
    ("kn_nn", KnDensidad, "k", [1, 3, 5, 10, 20, 50, 100]),
    ("histograma", Histograma, "b", [5, 10, 15, 20, 30, 50]),
    ("k_nn", KNN, "k", [1, 3, 5, 9, 15, 25, 51, 101]),
]


def crear(clase, param, valor):
    return clase() if param is None else clase(**{param: valor})


def evaluar_metodo(version, f, nombre, clase, param, rejilla):
    """Búsqueda en val y evaluación en test de un método en un fold."""
    busqueda, mejor = [], None
    for valor in rejilla:
        t = time.time()
        modelo = crear(clase, param, valor).fit(f["X_train"], f["y_train"])
        t_fit = time.time() - t
        pred = modelo.predict(f["X_val"])
        f1 = f1_score(f["y_val"], pred, average="macro")
        busqueda.append({"version": version, "fold": f["fold"], "metodo": nombre,
                         "hiperparametro": param, "valor": valor, "f1_val": f1,
                         "acc_val": accuracy_score(f["y_val"], pred),
                         "tiempo_s": time.time() - t})
        if mejor is None or f1 > mejor[0]:  # en empate se queda el primero de la rejilla
            mejor = (f1, valor, modelo, t_fit)

    f1_val, valor, modelo, t_fit = mejor
    t = time.time()
    P = modelo.predict_proba(f["X_test"])
    pred = modelo.clases[P.argmax(axis=1)]
    resultado = {"version": version, "fold": f["fold"], "metodo": nombre,
                 "hiperparametro": param, "valor": valor, "f1_val": f1_val,
                 "f1_test": f1_score(f["y_test"], pred, average="macro"),
                 "acc_test": accuracy_score(f["y_test"], pred),
                 "tiempo_s": t_fit + time.time() - t}  # entrenar + predecir test
    predicciones = pd.DataFrame({"version": version, "fold": f["fold"], "metodo": nombre,
                                 "id": f["id_test"], "real": f["y_test"], "predicho": pred,
                                 "confianza": P.max(axis=1).round(4)})
    return busqueda, resultado, predicciones


def main():
    busqueda, resultados, predicciones = [], [], []
    for version in VERSIONES:
        folds = [estandarizar(f) for f in cargar_folds(version)]
        for f in folds:
            for nombre, clase, param, rejilla in METODOS:
                b, r, p = evaluar_metodo(version, f, nombre, clase, param, rejilla)
                busqueda += b
                resultados.append(r)
                predicciones.append(p)
                config = "-" if param is None else f"{param}={r['valor']}"
                print(f"{version:10} {f['fold']}  {nombre:12} {config:8}  "
                      f"F1 val {r['f1_val']:.3f}  test {r['f1_test']:.3f}")

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(busqueda).to_csv(RESULTS / "busqueda.csv", index=False)
    pd.DataFrame(resultados).to_csv(RESULTS / "resultados.csv", index=False)
    pd.concat(predicciones).to_csv(RESULTS / "predicciones.csv", index=False)
    print("Guardado en", RESULTS)


if __name__ == "__main__":
    main()
