from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"

SEED = 42
K = 5


def make_splits(ids, y, k=K, seed=SEED):
    """DataFrame con 'id' y fold_0..fold_{k-1} con 'train', 'val' o 'test'."""
    ids = np.asarray(ids)
    y = np.asarray(y)
    pos = np.arange(len(y))
    out = pd.DataFrame({"id": ids})

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (resto, test) in enumerate(skf.split(pos, y)):
        # 25 % del 80 % restante = 20 % del total
        train, val = train_test_split(
            resto, test_size=0.25, stratify=y[resto], random_state=seed
        )
        col = np.empty(len(y), dtype=object)
        col[train], col[val], col[test] = "train", "val", "test"
        out[f"fold_{f}"] = col
    return out


if __name__ == "__main__":
    for version in ["balanced", "imbalanced"]:
        df = pd.read_csv(PROC / f"dataset_{version}.csv")
        sp = make_splits(df["id"], df["track_genre"])

        # cada canción es test en un único fold
        assert ((sp.iloc[:, 1:] == "test").sum(axis=1) == 1).all()

        sp.to_csv(PROC / f"splits_{version}.csv", index=False)
        print(f"{version}: {sp.shape}")