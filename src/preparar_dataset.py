from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

FEATS = [
     "duration_ms", "danceability", "energy", "speechiness", 
     "acousticness", "instrumentalness", "liveness", "valence", 
     "tempo",
]

GENEROS = ["classical", "metal", "house", "samba", "techno",
           "blues", "afrobeat", "hip-hop", "reggae", "punk"]

df = pd.read_csv(ROOT / "data" / "raw" / "dataset.csv")
n0 = len(df)

# filtrar primero los géneros elegidos
df = df[df["track_genre"].isin(GENEROS)]

# eliminar tempo o duración = 0
df = df[(df["tempo"] > 0) & (df["duration_ms"] > 0)]

# eliminar duplicados de misma canción con distinto track_id
# dentro de un género: nos quedamos con una
df = df.drop_duplicates(subset=["artists", "track_name", "track_genre"])
# entre géneros (solo entre los 10): se quitan todas las apariciones
df = df[~df.duplicated(subset=["artists", "track_name"], keep=False)]

# features y clase, y un id único por canción
df = df[FEATS + ["track_genre"]].reset_index(drop=True) # reset opara que el index sea consecutivo y no tenga huecos
df.insert(0, "id", df.index)

df.to_csv(ROOT / "data" / "processed" / "dataset_clean.csv", index=False)

print(f"Filas: {n0} -> {len(df)}")
print(df["track_genre"].value_counts())