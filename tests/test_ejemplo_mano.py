"""Pruebas C4: reproducción exacta paso a paso del ejemplo resuelto a mano en C2.

Contexto del ejemplo manual (Riesgo Crediticio simplificado):
- Mini-lote de m = 2 solicitantes con 2 variables normalizadas (x1=deuda/ingreso, x2=monto/ingreso):
    * Solicitante 1: x^(1) = [0.8, 0.6], etiqueta y^(1) = 1 (Alto riesgo)
    * Solicitante 2: x^(2) = [0.2, 0.4], etiqueta y^(2) = 0 (Bajo riesgo)
- Arquitectura: 2 -> 2 -> 1
    * Capa oculta 1: 2 neuronas con activación ReLU
    * Capa de salida: 1 neurona con activación Sigmoide
    * Función de pérdida: Entropía Cruzada Binaria (BCE)
    * Optimizador: SGD con tasa de aprendizaje eta = 0.1
- Pesos y sesgos iniciales fijados para el cálculo manual:
    * W^(1) = [[0.5, -0.3], [0.4, 0.6]],  b^(1) = [0.1, 0.2]
    * W^(2) = [[0.7], [-0.5]],            b^(2) = [0.1]
"""

import numpy as np
import pytest

from src.modelo_propio import RedNeuronalPropia
from src.verificacion import ejecutar_ejemplo_a_mano_c2


@pytest.fixture(scope="module")
def resultado_c2() -> dict[str, object]:
    """Ejecuta una sola vez la iteración completa del ejemplo a mano C2."""
    return ejecutar_ejemplo_a_mano_c2()


def test_c2_conteo_parametros(resultado_c2: dict[str, object]) -> None:
    """Verifica la fórmula P = sum(n_{l-1} * n_l + n_l) para la red 2 -> 2 -> 1.

    Cálculo manual:
    - Capa Oculta 1 (2 -> 2): 2*2 pesos + 2 sesgos = 6 parámetros
    - Capa Salida   (2 -> 1): 2*1 pesos + 1 sesgo  = 3 parámetros
    - Total = 6 + 3 = 9 parámetros entrenables.
    """
    assert resultado_c2["n_parametros"] == 9
    assert "9" in str(resultado_c2["formula_parametros"])

    detalle = resultado_c2["detalle_parametros"]
    assert len(detalle) == 2
    assert detalle[0]["subtotal"] == 6
    assert detalle[1]["subtotal"] == 3


def test_c2_propagacion_adelante_y_perdida(resultado_c2: dict[str, object]) -> None:
    """Comprueba paso a paso Z^(1), A^(1), Z^(2), y_hat y la pérdida BCE inicial.

    Cuentas manuales:
    - Z^(1) = X @ W^(1) + b^(1) = [[0.74, 0.32], [0.36, 0.38]]
    - Como todas las entradas de Z^(1) > 0, ReLU deja A^(1) = Z^(1)
    - Z^(2) = A^(1) @ W^(2) + b^(2) = [[0.458], [0.162]]
    - y_hat = sigmoid(Z^(2)) = [[0.612540], [0.540412]]
    - L = -(ln(0.612540) + ln(1 - 0.540412)) / 2 = (0.490142 + 0.777424) / 2 = 0.633783
    """
    z1_esperado = np.array([[0.74, 0.32], [0.36, 0.38]])
    assert np.allclose(resultado_c2["Z1"], z1_esperado, atol=1e-6)
    assert np.allclose(resultado_c2["A1"], z1_esperado, atol=1e-6)

    z2_esperado = np.array([[0.458], [0.162]])
    y_hat_esperado = np.array([[0.612540], [0.540412]])
    assert np.allclose(resultado_c2["Z2"], z2_esperado, atol=1e-6)
    assert np.allclose(resultado_c2["y_hat"], y_hat_esperado, atol=1e-5)

    # Pérdida promedio inicial del mini-lote
    assert np.isclose(resultado_c2["perdida_inicial"], 0.633783, atol=1e-5)


def test_c2_retropropagacion_gradientes(resultado_c2: dict[str, object]) -> None:
    """Comprueba los gradientes exactos por regla de la cadena y el gradient check.

    Cuentas manuales:
    - dZ^(2) = (y_hat - y) / 2 = [[-0.193730], [0.270206]]
    - dW^(2) = A^(1)^T @ dZ^(2) = [[-0.046086], [0.040685]], db^(2) = [0.076476]
    - dZ^(1) = (dZ^(2) @ W^(2)^T) * I(Z^(1) > 0) = [[-0.135611, 0.096865], [0.189144, -0.135103]]
    - dW^(1) = X^T @ dZ^(1) = [[-0.070660, 0.050471], [-0.005709, 0.004078]]
    - db^(1) = [0.053533, -0.038238]
    """
    dw2_esperado = np.array([[-0.046086], [0.040685]])
    db2_esperado = np.array([[0.076476]])
    dw1_esperado = np.array([[-0.070660, 0.050471], [-0.005709, 0.004078]])
    db1_esperado = np.array([[0.053533, -0.038238]])

    assert np.allclose(resultado_c2["dW2"], dw2_esperado, atol=1e-5)
    assert np.allclose(resultado_c2["db2"], db2_esperado, atol=1e-5)
    assert np.allclose(resultado_c2["dW1"], dw1_esperado, atol=1e-5)
    assert np.allclose(resultado_c2["db1"], db1_esperado, atol=1e-5)

    # Contraste adicional contra diferencias finitas centrales (epsilon = 1e-5)
    assert resultado_c2["error_rel_gradiente"] < 1e-7


def test_c2_actualizacion_sgd_y_reduccion_perdida(resultado_c2: dict[str, object]) -> None:
    """Comprueba los pesos actualizados (theta_nuevo = theta - 0.1 * grad) y caída de L.

    Cuentas manuales tras 1 iteración SGD (eta = 0.1):
    - W^(2)_nuevo = [[0.704609], [-0.504068]], b^(2)_nuevo = [[0.092352]]
    - W^(1)_nuevo = [[0.507066, -0.305047], [0.400571, 0.599592]]
    - b^(1)_nuevo = [[0.094647, 0.203824]]
    - Pérdida nueva L_nuevo = 0.631629 < 0.633783 (descenso efectivo de -0.002153).
    """
    w2_nuevo_esp = np.array([[0.704609], [-0.504068]])
    b2_nuevo_esp = np.array([[0.092352]])
    w1_nuevo_esp = np.array([[0.507066, -0.305047], [0.400571, 0.599592]])
    b1_nuevo_esp = np.array([[0.094647, 0.203824]])

    assert np.allclose(resultado_c2["W2_nuevo"], w2_nuevo_esp, atol=1e-5)
    assert np.allclose(resultado_c2["b2_nuevo"], b2_nuevo_esp, atol=1e-5)
    assert np.allclose(resultado_c2["W1_nuevo"], w1_nuevo_esp, atol=1e-5)
    assert np.allclose(resultado_c2["b1_nuevo"], b1_nuevo_esp, atol=1e-5)

    assert np.isclose(resultado_c2["perdida_nueva"], 0.631629, atol=1e-5)
    assert resultado_c2["perdida_nueva"] < resultado_c2["perdida_inicial"]


def test_c2_consistencia_salida_probabilidades(resultado_c2: dict[str, object]) -> None:
    """Verifica que predict_proba devuelve [1 - y_hat, y_hat] y suma 1 por solicitante."""
    modelo = RedNeuronalPropia(capas_ocultas=(2,), activacion="relu", tasa_aprendizaje=0.1)
    modelo.clases_ = np.array([0, 1])
    modelo.es_binario_ = True
    modelo.arquitectura_ = [2, 2, 1]
    modelo.pesos_ = [
        np.array([[0.5, -0.3], [0.4, 0.6]], dtype=np.float64),
        np.array([[0.7], [-0.5]], dtype=np.float64),
    ]
    modelo.sesgos_ = [
        np.array([[0.1, 0.2]], dtype=np.float64),
        np.array([[0.1]], dtype=np.float64),
    ]

    probs = modelo.predict_proba(resultado_c2["X"])
    assert probs.shape == (2, 2)
    assert np.allclose(probs[:, 1:2], resultado_c2["y_hat"], atol=1e-9)
    assert np.allclose(probs[:, 0], 1.0 - probs[:, 1], atol=1e-9)
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-9)
