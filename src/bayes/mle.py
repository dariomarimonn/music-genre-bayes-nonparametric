import numpy as np

from .naive_bayes import calcular_priors, softmax


def medias_y_covarianzas(X, y, lam):
    """Media y covarianza completa (ddof=0) de cada clase, con + λI en la diagonal.

    Devuelve: clases (n_clases,), medias (n_clases, 9), covarianzas (n_clases, 9, 9).
    """
    clases = np.unique(y)
    d = X.shape[1]
    medias = np.zeros((len(clases), d))
    covs = np.zeros((len(clases), d, d))
    for i, c in enumerate(clases):
        Xc = X[y == c]
        medias[i] = Xc.mean(axis=0)
        covs[i] = np.cov(Xc, rowvar=False, bias=True) + lam * np.eye(d)  # bias=True: ddof=0
    return clases, medias, covs


def log_gaussiana_multivariante(X, medias, covs):
    """Log-densidad de la gaussiana multivariante de cada clase.

    X: (n, 9), medias: (n_clases, 9), covs: (n_clases, 9, 9).
    Devuelve: (n, n_clases).
    """
    n, d = X.shape
    log_dens = np.zeros((n, len(medias)))
    for i in range(len(medias)):
        dif = X - medias[i]                            # (n, 9)
        inv = np.linalg.inv(covs[i])                   # (9, 9)
        mahalanobis = np.sum(dif @ inv * dif, axis=1)  # (n,)
        _, log_det = np.linalg.slogdet(covs[i])        # log|Σ| sin desbordar
        log_dens[:, i] = -0.5 * (d * np.log(2 * np.pi) + log_det + mahalanobis)
    return log_dens


class MLE:
    """Gaussiana multivariante por clase con covarianza completa (regularizada con λ)."""

    def __init__(self, lam=0.0):
        self.lam = lam

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.clases, self.medias, self.covs = medias_y_covarianzas(X, y, self.lam)
        self.priors = calcular_priors(y, self.clases)
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        log_post = np.log(self.priors) + log_gaussiana_multivariante(X, self.medias, self.covs)
        return softmax(log_post)

    def predict(self, X):
        return self.clases[self.predict_proba(X).argmax(axis=1)]
