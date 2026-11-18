import numpy as np


def estadisticos_por_clase(X, y):
    """Media y varianza (ddof=0) de cada feature, por clase.

    Devuelve: clases (n_clases,), medias (n_clases, 9), varianzas (n_clases, 9).
    """
    clases = np.unique(y)
    medias = np.zeros((len(clases), X.shape[1]))
    varianzas = np.zeros((len(clases), X.shape[1]))
    for i, c in enumerate(clases):
        Xc = X[y == c]
        medias[i] = Xc.mean(axis=0)
        varianzas[i] = Xc.var(axis=0)  # ddof=0 por defecto en numpy
    return clases, medias, varianzas


def calcular_priors(y, clases):
    """Proporción de cada clase en el train, en el mismo orden que `clases`."""
    return np.array([np.mean(y == c) for c in clases])


def log_gaussiana(X, medias, varianzas):
    """Suma de log-densidades gaussianas de las 9 features, para cada clase.

    X: (n, 9), medias y varianzas: (n_clases, 9).
    Devuelve: (n, n_clases).
    """
    X = X[:, None, :]            # (n, 1, 9)
    medias = medias[None, :, :]  # (1, n_clases, 9)
    var = varianzas[None, :, :]  # (1, n_clases, 9)
    log_dens = -0.5 * np.log(2 * np.pi * var) - (X - medias) ** 2 / (2 * var)
    return log_dens.sum(axis=2)


def softmax(log_p):
    """Convierte log-posteriores sin normalizar en probabilidades por fila."""
    log_p = log_p - log_p.max(axis=1, keepdims=True)  # evita overflow/underflow
    p = np.exp(log_p)
    return p / p.sum(axis=1, keepdims=True)






class NaiveBayes:
    """Naïve Bayes gaussiano: cada feature es independiente dentro de su clase."""

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.clases, self.medias, self.varianzas = estadisticos_por_clase(X, y)
        self.priors = calcular_priors(y, self.clases)
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        log_post = np.log(self.priors) + log_gaussiana(X, self.medias, self.varianzas)
        return softmax(log_post)

    def predict(self, X):
        return self.clases[self.predict_proba(X).argmax(axis=1)]