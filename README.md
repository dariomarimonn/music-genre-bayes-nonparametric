# Clasificadores bayesianos y no paramétricos

Clasificación de 10 géneros musicales a partir de 9 features de audio con MLE, Naïve Bayes, histograma, Parzen, kn-NN y la regla k-NN. Todos los métodos están implementados con NumPy. Se comparan en una versión balanceada y otra desbalanceada del dataset, mediante validación cruzada de 5 folds y con el F1 macro como métrica principal.

## Resultados

F1 macro en test (media ± desviación en 5 folds):

| Método | Balanceada | Desbalanceada |
|---|---|---|
| Naïve Bayes | .463 ± .007 | .460 ± .010 |
| MLE | .506 ± .009 | .497 ± .011 |
| Histograma | .519 ± .007 | .512 ± .014 |
| Parzen | .520 ± .012 | .513 ± .015 |
| kn-NN | .519 ± .005 | .515 ± .004 |
| k-NN | .526 ± .009 | .519 ± .010 |

F1 por género y método en la versión balanceada:

![F1 por género y método](results/fig_f1_genero.png)

## Dataset

[Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (Kaggle), en `data/raw/dataset.csv`.

## Ejecución

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Los notebooks de `notebooks/` están numerados del 01 al 09 y se ejecutan en orden. Los notebooks 02 a 04 generan los datos de `data/processed/` y el 08 ejecuta `src/experimentos.py`, que guarda los resultados en `results/`. Deben abrirse desde la carpeta del proyecto.

## Memoria y notebooks

`memoria.pdf` (3 páginas) contiene el análisis y las conclusiones. Los notebooks recogen el procedimiento y las decisiones tomadas en cada fase, con el código y su explicación.

## Estructura

- `notebooks/`: un notebook por fase, desde el análisis de los datos hasta los resultados.
- `src/`: scripts y modelos (`bayes/` y `no_parametrico/`).
- `data/`: dataset original y versiones procesadas.
- `results/`: resultados de los experimentos y figuras.
