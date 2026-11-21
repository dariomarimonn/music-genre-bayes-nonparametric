from math import lgamma, log, pi

import numpy as np

from bayes.naive_bayes import calcular_priors, softmax
from no_parametrico.parzen import distancias_cuadrado


def log_volumen_esfera(r, d):
    """Log del volumen de una hiperesfera de radio r en d dimensiones.

    V = π^(d/2) / Γ(d/2 + 1) · r^d. r: (n,). Devuelve: (n,).
    """
    log_C = (d / 2) * log(pi) - lgamma(d / 2 + 1)
    return log_C + d * np.log(r)


class KnDensidad:
    """kn-NN como estimador de densidad: p(x|c) = k / (n_c · V), con V la esfera hasta el k-ésimo vecino de c."""

    def __init__(self, k=10):
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.clases = np.unique(y)
        self.X_por_clase = [X[y == c] for c in self.clases]  # no hay más entrenamiento
        self.n_por_clase = np.array([len(Xc) for Xc in self.X_por_clase])
        self.priors = calcular_priors(y, self.clases)
        return self

    def radios(self, X):
        """Distancia de cada canción a su k-ésimo vecino de cada clase. Devuelve: (n, n_clases)."""
        X = np.asarray(X)
        radios = []
        for Xc in self.X_por_clase:
            D2 = distancias_cuadrado(X, Xc)                                  # (n, n_c)
            radios.append(np.partition(D2, self.k - 1, axis=1)[:, self.k - 1])  # k-ésima menor, sin ordenar todo
        return np.sqrt(np.column_stack(radios))

    def predict_proba(self, X):
        X = np.asarray(X)
        d = X.shape[1]
        r = np.maximum(self.radios(X), 1e-12)  # evita log(0) si una canción coincide con una de train
        log_p = np.log(self.k) - np.log(self.n_por_clase) - log_volumen_esfera(r, d)  # (n, n_clases)
        return softmax(np.log(self.priors) + log_p)

    def predict(self, X):
        return self.clases[self.predict_proba(X).argmax(axis=1)]
