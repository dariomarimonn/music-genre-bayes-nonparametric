import numpy as np

from bayes.naive_bayes import calcular_priors, softmax


def bordes_cuantiles(x, b):
    """Bordes de b bins con el mismo número de canciones (cuantiles) para una feature.

    x: (n,). Devuelve los bordes sin repetir: si muchas canciones valen lo mismo
    (p. ej. instrumentalness = 0), varios bordes coinciden y esos bins se fusionan.
    """
    return np.unique(np.quantile(x, np.linspace(0, 1, b + 1)))


def indice_bin(x, bordes):
    """Bin de cada valor de x. Lo que queda fuera del rango del train va al bin extremo.

    x: (n,). Devuelve: (n,) con valores entre 0 y n_bins - 1.
    """
    n_bins = len(bordes) - 1
    return np.clip(np.searchsorted(bordes[1:-1], x, side="right"), 0, n_bins - 1)


class Histograma:
    """Producto de histogramas 1D por clase (un "Naïve Bayes no paramétrico").

    Un histograma conjunto en 9 dimensiones tiene b^9 celdas, casi todas vacías, así que
    se supone independencia entre features dentro de cada clase, como en Naïve Bayes.
    """

    def __init__(self, b=10, alpha=1.0):
        self.b = b
        self.alpha = alpha  # suavizado de Laplace: evita densidad 0 en bins vacíos

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.clases = np.unique(y)
        self.priors = calcular_priors(y, self.clases)
        self.bordes = [bordes_cuantiles(X[:, j], self.b) for j in range(X.shape[1])]  # comunes a todas las clases

        # log_dens[j]: (n_clases, n_bins_j), log-densidad de cada bin de la feature j en cada clase
        self.log_dens = []
        for j, bordes in enumerate(self.bordes):
            n_bins = len(bordes) - 1
            anchos = np.diff(bordes)
            idx = indice_bin(X[:, j], bordes)
            tabla = np.zeros((len(self.clases), n_bins))
            for i, c in enumerate(self.clases):
                cuentas = np.bincount(idx[y == c], minlength=n_bins)
                prob = (cuentas + self.alpha) / (cuentas.sum() + self.alpha * n_bins)
                tabla[i] = np.log(prob) - np.log(anchos)  # probabilidad del bin / ancho = densidad
            self.log_dens.append(tabla)
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        log_p = np.zeros((len(X), len(self.clases)))
        for j, bordes in enumerate(self.bordes):
            idx = indice_bin(X[:, j], bordes)  # (n,)
            log_p += self.log_dens[j][:, idx].T  # (n, n_clases): suma de logs = producto de densidades
        return softmax(np.log(self.priors) + log_p)

    def predict(self, X):
        return self.clases[self.predict_proba(X).argmax(axis=1)]
