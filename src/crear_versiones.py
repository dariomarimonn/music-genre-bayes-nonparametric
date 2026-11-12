from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"

SEED = 42
OBJETIVO = 1.10    #  objetivo de la versión balanceada 


def mean_ir(y):
    counts = pd.Series(y).value_counts()
    return float((counts.max() / counts).mean())


df = pd.read_csv(PROC / "dataset_clean.csv")
counts = df["track_genre"].value_counts()

# versión desbalanceada: el mismo dataset 
df.to_csv(PROC / "dataset_imbalanced.csv", index=False)

# versión balanceada: se recortan las clases grandes al mayor tope que deja MeanIR <= OBJETIVO
for cap in range(int(counts.max()), int(counts.min()) - 1, -1):
    c = counts.clip(upper=cap)
    if (c.max() / c).mean() <= OBJETIVO:
        break

partes = [g.sample(n=min(len(g), cap), random_state=SEED)
          for _, g in df.groupby("track_genre")]
bal = pd.concat(partes).sample(frac=1, random_state=SEED).reset_index(drop=True)
assert mean_ir(bal["track_genre"]) < 1.15
bal.to_csv(PROC / "dataset_balanced.csv", index=False)

print(f"Cap por clase: {cap}")
print(pd.DataFrame({"desbalanceada": counts,
                    "balanceada": bal["track_genre"].value_counts()}).to_string())
print(f"MeanIR: {mean_ir(df['track_genre']):.3f} -> {mean_ir(bal['track_genre']):.3f}")