"""Implementación desde cero de un Perceptrón Multicapa (MLP) con retropropagación.

Restricción académica cumplida: únicamente Python estándar y NumPy.
"""

from __future__ import annotations

import numpy as np
from src.preprocesamiento import codificar_one_hot


class RedNeuronalPropia:
    """Perceptrón Multicapa (MLP) configurable entrenado con SGD por mini-lotes.

    Sigue la interfaz estándar tipo scikit-learn:
    - Hiperparámetros recibidos en __init__.
    - Métodos fit, predict, predict_proba.
    - Atributos aprendidos terminados en guion bajo (_).
    - Registro de historial por época para análisis y simulador.
    """

    ACTIVACIONES_VALIDAS = ("relu", "sigmoid", "tanh")
    INICIALIZACIONES_VALIDAS = ("he", "glorot", "aleatoria_grande", "ceros")

    def __init__(
        self,
        capas_ocultas: tuple[int, ...] = (16, 8),
        activacion: str = "relu",
        tasa_aprendizaje: float = 0.01,
        tamano_lote: int = 32,
        epocas: int = 200,
        inicializacion: str = "he",
        random_state: int | None = None,
        guardar_snapshots: bool = False,
        intervalo_snapshot: int = 1,
    ) -> None:
        if activacion not in self.ACTIVACIONES_VALIDAS:
            raise ValueError(
                f"Activación '{activacion}' inválida. Opciones: {self.ACTIVACIONES_VALIDAS}"
            )
        if inicializacion not in self.INICIALIZACIONES_VALIDAS:
            raise ValueError(
                f"Inicialización '{inicializacion}' inválida. Opciones: {self.INICIALIZACIONES_VALIDAS}"
            )
        if tasa_aprendizaje <= 0:
            raise ValueError("tasa_aprendizaje debe ser positiva.")
        if tamano_lote < 1:
            raise ValueError("tamano_lote debe ser >= 1.")
        if epocas < 1:
            raise ValueError("epocas debe ser >= 1.")

        self.capas_ocultas = tuple(int(n) for n in capas_ocultas)
        self.activacion = activacion
        self.tasa_aprendizaje = float(tasa_aprendizaje)
        self.tamano_lote = int(tamano_lote)
        self.epocas = int(epocas)
        self.inicializacion = inicializacion
        self.random_state = random_state
        self.guardar_snapshots = bool(guardar_snapshots)
        self.intervalo_snapshot = max(1, int(intervalo_snapshot))

        # Atributos aprendidos (convención scikit-learn terminados en _)
        self.pesos_: list[np.ndarray] = []
        self.sesgos_: list[np.ndarray] = []
        self.clases_: np.ndarray | None = None
        self.arquitectura_: list[int] = []
        self.n_parametros_: int = 0
        self.es_binario_: bool = True
        self.historial_perdida_: list[float] = []
        self.historial_exactitud_: list[float] = []
        self.historial_perdida_val_: list[float] = []
        self.historial_exactitud_val_: list[float] = []
        self.historial_pesos_: list[tuple[int, list[np.ndarray], list[np.ndarray]]] = []

    @staticmethod
    def _sigmoide(z: np.ndarray) -> np.ndarray:
        """Sigmoide numéricamente estable evitando desbordamiento en exp(-z)."""
        z_clip = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z_clip))

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        """Softmax estable restando el máximo por fila."""
        z_estable = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(np.clip(z_estable, -500.0, 500.0))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _activar_oculta(self, z: np.ndarray) -> np.ndarray:
        if self.activacion == "relu":
            return np.maximum(0.0, z)
        if self.activacion == "sigmoid":
            return self._sigmoide(z)
        return np.tanh(z)

    def _derivada_oculta(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        if self.activacion == "relu":
            return (z > 0.0).astype(np.float64)
        if self.activacion == "sigmoid":
            return a * (1.0 - a)
        return 1.0 - np.square(a)

    def inicializar_parametros(self, n_entrada: int, n_salida: int) -> None:
        """Inicializa matrices de pesos W^(l) y vectores de sesgos b^(l)."""
        self.arquitectura_ = [int(n_entrada), *self.capas_ocultas, int(n_salida)]
        rng = np.random.default_rng(self.random_state)

        self.pesos_ = []
        self.sesgos_ = []

        for idx in range(len(self.arquitectura_) - 1):
            n_in = self.arquitectura_[idx]
            n_out = self.arquitectura_[idx + 1]

            if self.inicializacion == "he":
                std = np.sqrt(2.0 / n_in)
                W = rng.normal(0.0, std, size=(n_in, n_out))
            elif self.inicializacion == "glorot":
                std = np.sqrt(2.0 / (n_in + n_out))
                W = rng.normal(0.0, std, size=(n_in, n_out))
            elif self.inicializacion == "aleatoria_grande":
                W = rng.normal(0.0, 2.0, size=(n_in, n_out))
            else:  # "ceros"
                W = np.zeros((n_in, n_out), dtype=np.float64)

            b = np.zeros((1, n_out), dtype=np.float64)
            self.pesos_.append(W.astype(np.float64))
            self.sesgos_.append(b)

        total, _, _ = self.contar_parametros()
        self.n_parametros_ = total

    def contar_parametros(self) -> tuple[int, list[dict[str, int | str]], str]:
        """Calcula el número total de parámetros entrenables: P = sum(n_{l-1}*n_l + n_l)."""
        if not self.arquitectura_:
            return 0, [], "Modelo sin arquitectura inicializada."

        detalle: list[dict[str, int | str]] = []
        terminos: list[str] = []
        total = 0

        for idx in range(len(self.arquitectura_) - 1):
            n_in = self.arquitectura_[idx]
            n_out = self.arquitectura_[idx + 1]
            n_pesos = n_in * n_out
            n_sesgos = n_out
            subtotal = n_pesos + n_sesgos
            total += subtotal
            tipo = "Salida" if idx == len(self.arquitectura_) - 2 else f"Oculta {idx + 1}"
            detalle.append(
                {
                    "capa": tipo,
                    "n_entrada": n_in,
                    "n_salida": n_out,
                    "pesos": n_pesos,
                    "sesgos": n_sesgos,
                    "subtotal": subtotal,
                }
            )
            terminos.append(f"({n_in}·{n_out} + {n_out})")

        formula = "P = " + " + ".join(terminos) + f" = {total}"
        return total, detalle, formula

    def forward_con_cache(
        self,
        X: np.ndarray,
        pesos: list[np.ndarray] | None = None,
        sesgos: list[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
        """Propagación hacia adelante guardando A_prev, Z y A para retropropagación."""
        w_lista = self.pesos_ if pesos is None else pesos
        b_lista = self.sesgos_ if sesgos is None else sesgos

        a_actual = np.asarray(X, dtype=np.float64)
        caches: list[dict[str, np.ndarray]] = []
        n_capas = len(w_lista)

        for idx in range(n_capas):
            z = a_actual @ w_lista[idx] + b_lista[idx]
            if idx < n_capas - 1:
                a_siguiente = self._activar_oculta(z)
            else:
                a_siguiente = self._sigmoide(z) if self.es_binario_ else self._softmax(z)

            caches.append({"A_prev": a_actual, "Z": z, "A": a_siguiente})
            a_actual = a_siguiente

        return a_actual, caches

    def _preparar_objetivo(self, y: np.ndarray) -> np.ndarray:
        """Convierte etiquetas a columna (m, 1) en binario o one-hot (m, K) en multiclase."""
        y_arr = np.asarray(y)
        if self.clases_ is None:
            raise RuntimeError("clases_ no inicializado.")

        mapa = {clase: i for i, clase in enumerate(self.clases_)}
        indices = np.array([mapa[val] for val in y_arr.ravel()], dtype=int)
        if self.es_binario_:
            return indices.reshape(-1, 1).astype(np.float64)
        return codificar_one_hot(indices, len(self.clases_))

    def calcular_perdida(self, y_objetivo: np.ndarray, y_pred: np.ndarray) -> float:
        """Entropía cruzada binaria (sigmoide) o categórica (softmax)."""
        eps = 1e-12
        y_clip = np.clip(y_pred, eps, 1.0 - eps)
        m = y_objetivo.shape[0]
        if self.es_binario_:
            perdida = -np.sum(
                y_objetivo * np.log(y_clip) + (1.0 - y_objetivo) * np.log(1.0 - y_clip)
            ) / m
        else:
            perdida = -np.sum(y_objetivo * np.log(y_clip)) / m
        return float(perdida)

    def backward_desde_cache(
        self, y_objetivo: np.ndarray, caches: list[dict[str, np.ndarray]]
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Retropropagación capa por capa mediante la regla de la cadena."""
        n_capas = len(self.pesos_)
        m = y_objetivo.shape[0]
        grad_pesos: list[np.ndarray | None] = [None] * n_capas
        grad_sesgos: list[np.ndarray | None] = [None] * n_capas

        # Para Sigmoide + BCE y Softmax + CE categórica, dL/dZ^(L) = (y_hat - y) / m
        a_salida = caches[-1]["A"]
        dZ = (a_salida - y_objetivo) / float(m)

        for idx in reversed(range(n_capas)):
            cache = caches[idx]
            A_prev = cache["A_prev"]
            grad_pesos[idx] = A_prev.T @ dZ
            grad_sesgos[idx] = np.sum(dZ, axis=0, keepdims=True)

            if idx > 0:
                dA_prev = dZ @ self.pesos_[idx].T
                Z_prev = caches[idx - 1]["Z"]
                A_oculto = caches[idx - 1]["A"]
                dZ = dA_prev * self._derivada_oculta(Z_prev, A_oculto)

        return grad_pesos, grad_sesgos  # type: ignore[return-value]

    def paso_entrenamiento(self, X_lote: np.ndarray, y_lote: np.ndarray) -> dict[str, object]:
        """Ejecuta exactamente 1 forward, 1 backward y 1 actualización SGD sobre un lote."""
        y_obj = self._preparar_objetivo(y_lote)
        y_pred, caches = self.forward_con_cache(X_lote)
        perdida = self.calcular_perdida(y_obj, y_pred)
        grad_w, grad_b = self.backward_desde_cache(y_obj, caches)

        for idx in range(len(self.pesos_)):
            self.pesos_[idx] = self.pesos_[idx] - self.tasa_aprendizaje * grad_w[idx]
            self.sesgos_[idx] = self.sesgos_[idx] - self.tasa_aprendizaje * grad_b[idx]

        return {
            "y_pred": y_pred,
            "caches": caches,
            "perdida": perdida,
            "grad_pesos": grad_w,
            "grad_sesgos": grad_b,
        }

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "RedNeuronalPropia":
        """Entrena la red neuronal mediante SGD por mini-lotes."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y).ravel()
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X e y deben tener el mismo número de muestras.")

        self.clases_ = np.unique(y_arr)
        n_clases = len(self.clases_)
        if n_clases < 2:
            raise ValueError("Se requieren al menos 2 clases para entrenar.")

        self.es_binario_ = n_clases == 2
        n_salida = 1 if self.es_binario_ else n_clases
        self.inicializar_parametros(X_arr.shape[1], n_salida)

        y_obj_total = self._preparar_objetivo(y_arr)
        y_val_obj = None
        X_val_arr = None
        if X_val is not None and y_val is not None:
            X_val_arr = np.asarray(X_val, dtype=np.float64)
            y_val_obj = self._preparar_objetivo(np.asarray(y_val).ravel())

        self.historial_perdida_ = []
        self.historial_exactitud_ = []
        self.historial_perdida_val_ = []
        self.historial_exactitud_val_ = []
        self.historial_pesos_ = []

        if self.guardar_snapshots:
            self.historial_pesos_.append(
                (0, [w.copy() for w in self.pesos_], [b.copy() for b in self.sesgos_])
            )

        rng = np.random.default_rng(self.random_state)
        n_muestras = X_arr.shape[0]

        for epoca in range(1, self.epocas + 1):
            indices = rng.permutation(n_muestras)
            X_barajado = X_arr[indices]
            y_barajado = y_obj_total[indices]

            for inicio in range(0, n_muestras, self.tamano_lote):
                fin = min(inicio + self.tamano_lote, n_muestras)
                X_lote = X_barajado[inicio:fin]
                y_lote = y_barajado[inicio:fin]

                y_pred_lote, caches = self.forward_con_cache(X_lote)
                grad_w, grad_b = self.backward_desde_cache(y_lote, caches)

                for idx in range(len(self.pesos_)):
                    self.pesos_[idx] -= self.tasa_aprendizaje * grad_w[idx]
                    self.sesgos_[idx] -= self.tasa_aprendizaje * grad_b[idx]

            # Métricas al cierre de la época sobre todo train (y val si existe)
            y_pred_train, _ = self.forward_con_cache(X_arr)
            perdida_train = self.calcular_perdida(y_obj_total, y_pred_train)
            exactitud_train = float(np.mean(self.predict(X_arr) == y_arr))
            self.historial_perdida_.append(perdida_train)
            self.historial_exactitud_.append(exactitud_train)

            if X_val_arr is not None and y_val_obj is not None:
                y_pred_val, _ = self.forward_con_cache(X_val_arr)
                perdida_val = self.calcular_perdida(y_val_obj, y_pred_val)
                exactitud_val = float(np.mean(self.predict(X_val_arr) == np.asarray(y_val).ravel()))
                self.historial_perdida_val_.append(perdida_val)
                self.historial_exactitud_val_.append(exactitud_val)

            if self.guardar_snapshots and (
                epoca % self.intervalo_snapshot == 0 or epoca == self.epocas
            ):
                self.historial_pesos_.append(
                    (epoca, [w.copy() for w in self.pesos_], [b.copy() for b in self.sesgos_])
                )

        return self

    def predecir_proba_con_pesos(
        self, X: np.ndarray, pesos: list[np.ndarray], sesgos: list[np.ndarray]
    ) -> np.ndarray:
        """Devuelve probabilidades de forma (n, n_clases) usando pesos arbitrarios."""
        if self.clases_ is None:
            raise RuntimeError("El modelo no ha sido entrenado.")
        salida, _ = self.forward_con_cache(X, pesos=pesos, sesgos=sesgos)
        if self.es_binario_:
            prob_pos = np.clip(salida, 0.0, 1.0)
            return np.hstack([1.0 - prob_pos, prob_pos])
        return salida

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Retorna matriz de probabilidades (n_muestras, n_clases) que suma 1 por fila."""
        if not self.pesos_:
            raise RuntimeError("Debe entrenar el modelo con fit() antes de predecir.")
        return self.predecir_proba_con_pesos(X, self.pesos_, self.sesgos_)

    def predict(self, X: np.ndarray, umbral: float = 0.5) -> np.ndarray:
        """Retorna las etiquetas de clase predichas."""
        if self.clases_ is None:
            raise RuntimeError("Debe entrenar el modelo con fit() antes de predecir.")
        probs = self.predict_proba(X)
        if self.es_binario_:
            indices = (probs[:, 1] >= umbral).astype(int)
        else:
            indices = np.argmax(probs, axis=1)
        return self.clases_[indices]

    def obtener_activaciones(self, X: np.ndarray) -> list[np.ndarray]:
        """Retorna la lista de activaciones [A^(1), ..., A^(L)] para inspección interna."""
        if not self.pesos_:
            raise RuntimeError("Debe entrenar el modelo con fit() antes de inspeccionar activaciones.")
        _, caches = self.forward_con_cache(X)
        return [c["A"] for c in caches]
