import numpy as np

from bayes.naive_bayes import calcular_priors, softmax


def distancias_cuadrado(X, Xc):
    """Distancia euclídea al cuadrado entre cada fila de X y cada fila de Xc.

    X: (n, 9), Xc: (n_c, 9). Devuelve: (n, n_c).
    Usa ||x - z||² = ||x||² + ||z||² - 2 x·z, sin bucles.
    """
    D2 = (X ** 2).sum(axis=1)[:, None] + (Xc ** 2).sum(axis=1)[None, :] - 2 * X @ Xc.T
    return np.maximum(D2, 0)  # quita negativos minúsculos por redondeo


def log_suma_exp(A):
    """log(sum(exp(A))) por filas sin desbordar. A: (n, m). Devuelve: (n,)."""
    m = A.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.exp(A - m).sum(axis=1))


def log_densidad_parzen(X, Xc, h):
    """Log-densidad de Parzen con kernel gaussiano de ancho h, para una clase.

    X: (n, 9) canciones a evaluar, Xc: (n_c, 9) canciones de train de la clase.
    Devuelve: (n,).
    """
    d = X.shape[1]
    log_K = -0.5 * d * np.log(2 * np.pi * h ** 2) - distancias_cuadrado(X, Xc) / (2 * h ** 2)  # (n, n_c)
    return log_suma_exp(log_K) - np.log(len(Xc))


class Parzen:
    """Ventana de Parzen con kernel gaussiano: densidad de cada clase como suma de gaussianas."""

    def __init__(self, h=0.5):
        self.h = h

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.clases = np.unique(y)
        self.X_por_clase = [X[y == c] for c in self.clases]  # no hay más entrenamiento
        self.priors = calcular_priors(y, self.clases)
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        log_p = np.column_stack([log_densidad_parzen(X, Xc, self.h) for Xc in self.X_por_clase])
        return softmax(np.log(self.priors) + log_p)

    def predict(self, X):
        return self.clases[self.predict_proba(X).argmax(axis=1)]
