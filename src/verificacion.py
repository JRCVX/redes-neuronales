"""Herramientas de verificación matemática (C4) para RedNeuronalPropia.

Incluye:
1. Verificación numérica del gradiente mediante diferencias finitas centrales:
   dL/dtheta ~= [L(theta + eps) - L(theta - eps)] / (2 * eps)
2. Reproducción exacta del ejemplo resuelto a mano (C2) en Riesgo Crediticio.
"""

from __future__ import annotations

import numpy as np
from src.modelo_propio import RedNeuronalPropia


def verificacion_numerica_gradiente(
    modelo: RedNeuronalPropia,
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float = 1e-5,
) -> tuple[float, list[dict[str, float | str]]]:
    """Compara gradientes analíticos de backward contra diferencias finitas centrales."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_obj = modelo._preparar_objetivo(np.asarray(y).ravel())

    _, caches = modelo.forward_con_cache(X_arr)
    grad_w_analitico, grad_b_analitico = modelo.backward_desde_cache(y_obj, caches)

    detalle_capas: list[dict[str, float | str]] = []
    error_rel_global = 0.0

    for idx in range(len(modelo.pesos_)):
        for tipo, lista_param, lista_grad in (
            ("W", modelo.pesos_, grad_w_analitico),
            ("b", modelo.sesgos_, grad_b_analitico),
        ):
            matriz = lista_param[idx]
            grad_analitico = lista_grad[idx]
            grad_numerico = np.zeros_like(matriz)

            it = np.nditer(matriz, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                pos = it.multi_index
                valor_orig = float(matriz[pos])

                matriz[pos] = valor_orig + epsilon
                pred_mas, _ = modelo.forward_con_cache(X_arr)
                l_mas = modelo.calcular_perdida(y_obj, pred_mas)

                matriz[pos] = valor_orig - epsilon
                pred_menos, _ = modelo.forward_con_cache(X_arr)
                l_menos = modelo.calcular_perdida(y_obj, pred_menos)

                matriz[pos] = valor_orig
                grad_numerico[pos] = (l_mas - l_menos) / (2.0 * epsilon)
                it.iternext()

            num = np.linalg.norm(grad_analitico - grad_numerico)
            den = np.linalg.norm(grad_analitico) + np.linalg.norm(grad_numerico)
            error_rel = float(num / den) if den > 0.0 else 0.0
            error_rel_global = max(error_rel_global, error_rel)

            detalle_capas.append(
                {
                    "parametro": f"{tipo}^({idx + 1})",
                    "error_relativo": error_rel,
                    "error_absoluto_max": float(np.max(np.abs(grad_analitico - grad_numerico))),
                }
            )

    return error_rel_global, detalle_capas


def ejecutar_ejemplo_a_mano_c2() -> dict[str, object]:
    """Reproduce exactamente el ejemplo a mano de C2 (arquitectura 2 -> 2 -> 1).

    Caso: Riesgo Crediticio simplificado con 2 solicitantes:
      x1 = deuda/ingreso, x2 = monto/ingreso_anual
      Muestra 1: [0.8, 0.6] -> y = 1 (Alto riesgo)
      Muestra 2: [0.2, 0.4] -> y = 0 (Bajo riesgo)
    """
    X = np.array([[0.8, 0.6], [0.2, 0.4]], dtype=np.float64)
    y = np.array([1, 0], dtype=int)

    modelo = RedNeuronalPropia(
        capas_ocultas=(2,),
        activacion="relu",
        tasa_aprendizaje=0.1,
        tamano_lote=2,
        epocas=1,
        inicializacion="he",
        random_state=42,
    )
    modelo.clases_ = np.array([0, 1])
    modelo.es_binario_ = True
    modelo.arquitectura_ = [2, 2, 1]

    # Pesos iniciales exactos del ejemplo a mano
    modelo.pesos_ = [
        np.array([[0.5, -0.3], [0.4, 0.6]], dtype=np.float64),
        np.array([[0.7], [-0.5]], dtype=np.float64),
    ]
    modelo.sesgos_ = [
        np.array([[0.1, 0.2]], dtype=np.float64),
        np.array([[0.1]], dtype=np.float64),
    ]
    n_param, detalle_param, formula_param = modelo.contar_parametros()
    modelo.n_parametros_ = n_param

    # Verificación numérica del gradiente antes de actualizar pesos
    err_grad, detalle_grad = verificacion_numerica_gradiente(modelo, X, y, epsilon=1e-5)

    # 1 paso completo: forward + pérdida + backward + actualización SGD
    paso = modelo.paso_entrenamiento(X, y)
    caches = paso["caches"]
    y_obj = modelo._preparar_objetivo(y)
    y_pred_nuevo, _ = modelo.forward_con_cache(X)
    perdida_nueva = modelo.calcular_perdida(y_obj, y_pred_nuevo)

    return {
        "X": X,
        "y": y,
        "Z1": caches[0]["Z"],
        "A1": caches[0]["A"],
        "Z2": caches[1]["Z"],
        "y_hat": paso["y_pred"],
        "perdida_inicial": paso["perdida"],
        "dW1": paso["grad_pesos"][0],
        "db1": paso["grad_sesgos"][0],
        "dW2": paso["grad_pesos"][1],
        "db2": paso["grad_sesgos"][1],
        "W1_nuevo": modelo.pesos_[0],
        "b1_nuevo": modelo.sesgos_[0],
        "W2_nuevo": modelo.pesos_[1],
        "b2_nuevo": modelo.sesgos_[1],
        "perdida_nueva": perdida_nueva,
        "n_parametros": n_param,
        "detalle_parametros": detalle_param,
        "formula_parametros": formula_param,
        "error_rel_gradiente": err_grad,
        "detalle_gradiente": detalle_grad,
    }
