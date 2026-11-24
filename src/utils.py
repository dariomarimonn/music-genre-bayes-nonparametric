from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

FEATS = ["duration_ms", "danceability", "energy", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo"]


def cargar_folds(version: str) -> list[dict[str, str | np.ndarray]]:
    """Reparte una versión del dataset en folds de train/val/test.

    version: "balanced" o "imbalanced".

    Devuelve un diccionario por fold (fold_0, fold_1...) con las claves:
      "fold"                        nombre del fold
      "X_train", "X_val", "X_test"  features sin estandarizar, shape (n, 9)
      "y_train", "y_val", "y_test"  categorías, shape (n,)
      "id_test"                     id de cada canción de test, shape (n,), para guardar predicciones
    """
    df = pd.read_csv(PROCESSED / f"dataset_{version}.csv")
    sp = pd.read_csv(PROCESSED / f"splits_{version}.csv")
    d = df.merge(sp, on="id")
    nombres = [c for c in sp.columns if c.startswith("fold_")]

    folds = []
    for nombre in nombres:
        tr = d[d[nombre] == "train"]
        va = d[d[nombre] == "val"]
        te = d[d[nombre] == "test"]
        folds.append({
            "fold": nombre,
            "X_train": tr[FEATS].to_numpy(), "y_train": tr["track_genre"].to_numpy(),
            "X_val": va[FEATS].to_numpy(), "y_val": va["track_genre"].to_numpy(),
            "X_test": te[FEATS].to_numpy(), "y_test": te["track_genre"].to_numpy(),
            "id_test": te["id"].to_numpy(),
        })
    return folds


def estandarizar(fold: dict) -> dict:
    """Estandariza las features de un fold.
    El StandardScaler se ajusta solo con el train del fold y se aplica a
    train, val y test. Devuelve una copia del fold.
    """
    scaler = StandardScaler().fit(fold["X_train"])
    nuevo = dict(fold)
    for clave in ("X_train", "X_val", "X_test"):
        nuevo[clave] = scaler.transform(fold[clave])
    return nuevo