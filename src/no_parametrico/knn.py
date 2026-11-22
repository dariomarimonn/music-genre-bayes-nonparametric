import numpy as np

from no_parametrico.parzen import distancias_cuadrado


def k_vecinos(X, X_train, k):
    """Índices de las k canciones de train más cercanas a cada canción de X.

    X: (n, 9), X_train: (N, 9). Devuelve: (n, k), sin ordenar por distancia.
    """
    D2 = distancias_cuadrado(X, X_train)                # (n, N)
    return np.argpartition(D2, k - 1, axis=1)[:, :k]    # los k menores, sin ordenar todo


class KNN:
    """Regla k-NN: la probabilidad de cada clase es la fracción de los k vecinos que son de esa clase."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train = np.asarray(X)  # no hay más entrenamiento: se guarda todo el train
        self.y_train = np.asarray(y)
        self.clases = np.unique(self.y_train)
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        vecinos = self.y_train[k_vecinos(X, self.X_train, self.k)]   # (n, k) géneros de los vecinos
        votos = (vecinos[:, :, None] == self.clases).sum(axis=1)     # (n, n_clases)
        return votos / self.k

    def predict(self, X):
        # en caso de empate, argmax se queda con la primera clase en orden alfabético
        return self.clases[self.predict_proba(X).argmax(axis=1)]
