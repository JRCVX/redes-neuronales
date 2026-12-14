"""Utilidades de preprocesamiento implementadas desde cero en NumPy."""

import numpy as np


class EstandarizadorPropio:
    """Estandarización Z-score: x_norm = (x - media) / desviación_estándar.

    Se ajusta únicamente sobre el conjunto de entrenamiento para evitar fuga de datos.
    """

    def __init__(self) -> None:
        self.media_: np.ndarray | None = None
        self.escala_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "EstandarizadorPropio":
        """Calcula media y desviación estándar por columna."""
        matriz = np.asarray(X, dtype=np.float64)
        self.media_ = np.mean(matriz, axis=0)
        std = np.std(matriz, axis=0)
        # Evita división por cero en columnas constantes
        self.escala_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Aplica la transformación Z-score usando estadísticas aprendidas."""
        if self.media_ is None or self.escala_ is None:
            raise RuntimeError("Debe llamar a fit() antes de transform().")
        matriz = np.asarray(X, dtype=np.float64)
        return (matriz - self.media_) / self.escala_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Ajusta sobre X y retorna la matriz estandarizada."""
        return self.fit(X).transform(X)


def codificar_one_hot(y: np.ndarray, n_clases: int) -> np.ndarray:
    """Convierte etiquetas enteras 0..K-1 en matriz one-hot de forma (n, K)."""
    indices = np.asarray(y, dtype=int).ravel()
    matriz = np.zeros((indices.shape[0], n_clases), dtype=np.float64)
    matriz[np.arange(indices.shape[0]), indices] = 1.0
    return matriz
