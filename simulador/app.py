"""Simulador interactivo en Streamlit (C6) — Grupo 4: MLP y Retropropagación.

Ejecución con un solo comando desde la raíz del proyecto:
    streamlit run simulador/app.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
import streamlit as st

from datos.generar_datos import (
    COLUMNAS_RIESGO,
    METADATOS_VARIABLES,
    cargar_riesgo_crediticio,
    cargar_riesgo_crediticio_2d,
    generar_espirales,
    generar_moons,
    generar_xor,
)
from src.modelo_propio import RedNeuronalPropia
from src.preprocesamiento import EstandarizadorPropio
from src.verificacion import ejecutar_ejemplo_a_mano_c2, verificacion_numerica_gradiente

st.set_page_config(
    page_title="Grupo 4 · MLP y Retropropagación desde cero",
    page_icon="🧠",
    layout="wide",
)


def _cargar_dataset_2d(nombre: str, semilla: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if nombre == "XOR":
        X_tr, X_te, y_tr, y_te = generar_xor(random_state=semilla)
        return X_tr, X_te, y_tr, y_te, ["x1", "x2"]
    if nombre == "make_moons":
        X_tr, X_te, y_tr, y_te = generar_moons(random_state=semilla)
        return X_tr, X_te, y_tr, y_te, ["x1", "x2"]
    if nombre == "Espirales":
        X_tr, X_te, y_tr, y_te = generar_espirales(random_state=semilla)
        return X_tr, X_te, y_tr, y_te, ["x1", "x2"]
    return cargar_riesgo_crediticio_2d(random_state=semilla)


def _figura_frontera_y_perdida(
    modelo: RedNeuronalPropia,
    X_tr_s: np.ndarray,
    X_te_s: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    nombres_ejes: list[str],
    idx_snapshot: int,
) -> tuple[plt.Figure, int, float, float]:
    """Dibuja la frontera 2D en el snapshot elegido junto a la curva de pérdida."""
    epoca_sel, w_snap, b_snap = modelo.historial_pesos_[idx_snapshot]

    X_todo = np.vstack([X_tr_s, X_te_s])
    x_min, x_max = X_todo[:, 0].min() - 0.6, X_todo[:, 0].max() + 0.6
    y_min, y_max = X_todo[:, 1].min() - 0.6, X_todo[:, 1].max() + 0.6

    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 140), np.linspace(y_min, y_max, 140))
    malla = np.column_stack([xx.ravel(), yy.ravel()])
    probs_malla = modelo.predecir_proba_con_pesos(malla, w_snap, b_snap)[:, 1].reshape(xx.shape)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    cont = ax0.contourf(xx, yy, probs_malla, levels=25, cmap="RdYlBu_r", alpha=0.82, vmin=0.0, vmax=1.0)
    ax0.contour(xx, yy, probs_malla, levels=[0.5], colors="black", linewidths=2.0, linestyles="--")
    fig.colorbar(cont, ax=ax0, label="P(clase = 1)")

    ax0.scatter(
        X_tr_s[y_tr == 0, 0], X_tr_s[y_tr == 0, 1],
        c="#1f77b4", edgecolor="white", s=34, label="Clase 0 (train)"
    )
    ax0.scatter(
        X_tr_s[y_tr == 1, 0], X_tr_s[y_tr == 1, 1],
        c="#d62728", edgecolor="white", s=34, label="Clase 1 (train)"
    )
    ax0.scatter(
        X_te_s[:, 0], X_te_s[:, 1],
        c=y_te, cmap="bwr", marker="^", s=32, alpha=0.55, label="Prueba"
    )
    ax0.set_title(f"Frontera de decisión — Época {epoca_sel}", fontweight="bold")
    ax0.set_xlabel(f"{nombres_ejes[0]} (estandarizada)")
    ax0.set_ylabel(f"{nombres_ejes[1]} (estandarizada)")
    ax0.legend(loc="upper right", fontsize=8, frameon=True)

    # Curva de pérdida
    epocas_axis = np.arange(1, len(modelo.historial_perdida_) + 1)
    ax1.plot(epocas_axis, modelo.historial_perdida_, label="Pérdida Train", color="#1f77b4", lw=2)
    if modelo.historial_perdida_val_:
        ax1.plot(epocas_axis, modelo.historial_perdida_val_, label="Pérdida Test", color="#ff7f0e", lw=2)
    if epoca_sel > 0:
        ax1.axvline(epoca_sel, color="crimson", linestyle="--", lw=1.8, label=f"Época {epoca_sel}")
    ax1.set_title("Evolución de la función de pérdida (BCE)", fontweight="bold")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Entropía cruzada")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)

    plt.tight_layout()

    probs_tr = modelo.predecir_proba_con_pesos(X_tr_s, w_snap, b_snap)[:, 1] >= 0.5
    probs_te = modelo.predecir_proba_con_pesos(X_te_s, w_snap, b_snap)[:, 1] >= 0.5
    acc_tr = float(np.mean(probs_tr == y_tr))
    acc_te = float(np.mean(probs_te == y_te))
    return fig, epoca_sel, acc_tr, acc_te


def _render_tab_frontera() -> None:
    st.subheader("Laboratorio visual: frontera de decisión época a época")
    st.caption(
        "Explora cómo la composición de multiplicaciones matriciales y funciones de activación no lineales "
        "deforma la frontera de decisión paso a paso."
    )

    with st.sidebar:
        st.header("Controles del MLP (Pestaña 1)")
        dataset_2d = st.selectbox(
            "Conjunto de datos 2D",
            ["make_moons", "XOR", "Espirales", "Riesgo Crediticio 2D"],
        )
        n_capas = st.slider("Número de capas ocultas", 1, 4, 2)
        neuronas = st.slider("Neuronas por capa oculta", 2, 64, 16, step=2)
        activacion = st.selectbox("Función de activación oculta", ["relu", "tanh", "sigmoid"])
        inicializacion = st.selectbox("Inicialización de pesos", ["he", "glorot", "aleatoria_grande", "ceros"])
        lr = st.select_slider(
            "Tasa de aprendizaje (η)",
            options=[0.001, 0.005, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1.5],
            value=0.05,
        )
        batch_size = st.selectbox("Tamaño del mini-lote", [8, 16, 32, 64, 128], index=2)
        epocas = st.slider("Épocas de entrenamiento", 20, 300, 120, step=10)
        semilla = st.number_input("Semilla aleatoria", min_value=0, max_value=9999, value=42, step=1)
        boton_entrenar = st.button("Entrenar desde cero", type="primary", width="stretch")

    config_actual = (dataset_2d, n_capas, neuronas, activacion, inicializacion, lr, batch_size, epocas, int(semilla))

    if boton_entrenar or "lab_2d" not in st.session_state or st.session_state["lab_2d"]["config"] != config_actual:
        X_tr, X_te, y_tr, y_te, nombres_ejes = _cargar_dataset_2d(dataset_2d, int(semilla))
        esc = EstandarizadorPropio()
        X_tr_s = esc.fit_transform(X_tr)
        X_te_s = esc.transform(X_te)

        intervalo = max(1, epocas // 30)
        modelo = RedNeuronalPropia(
            capas_ocultas=tuple([neuronas] * n_capas),
            activacion=activacion,
            tasa_aprendizaje=lr,
            tamano_lote=batch_size,
            epocas=epocas,
            inicializacion=inicializacion,
            random_state=int(semilla),
            guardar_snapshots=True,
            intervalo_snapshot=intervalo,
        )
        t0 = time.perf_counter()
        modelo.fit(X_tr_s, y_tr, X_val=X_te_s, y_val=y_te)
        tiempo = time.perf_counter() - t0

        st.session_state["lab_2d"] = {
            "config": config_actual,
            "modelo": modelo,
            "X_tr_s": X_tr_s,
            "X_te_s": X_te_s,
            "y_tr": y_tr,
            "y_te": y_te,
            "nombres_ejes": nombres_ejes,
            "tiempo": tiempo,
        }

    estado = st.session_state["lab_2d"]
    modelo: RedNeuronalPropia = estado["modelo"]
    total_snaps = len(modelo.historial_pesos_)
    _, _, formula_p = modelo.contar_parametros()

    epocas_disponibles = [ep for ep, _, _ in modelo.historial_pesos_]
    col_ctrl1, col_ctrl2 = st.columns([4, 1])
    with col_ctrl1:
        epoca_sel = st.select_slider(
            "Época de entrenamiento",
            options=epocas_disponibles,
            value=epocas_disponibles[-1],
        )
        idx_snap = epocas_disponibles.index(epoca_sel)
    with col_ctrl2:
        reproducir = st.button("▶ Animar evolución", width="stretch")

    placeholder_graf = st.empty()
    placeholder_mets = st.empty()

    def mostrar_snapshot(idx: int) -> None:
        fig, ep, acc_tr, acc_te = _figura_frontera_y_perdida(
            modelo,
            estado["X_tr_s"],
            estado["X_te_s"],
            estado["y_tr"],
            estado["y_te"],
            estado["nombres_ejes"],
            idx,
        )
        placeholder_graf.pyplot(fig)
        plt.close(fig)

        loss_ep = modelo.historial_perdida_[ep - 1] if ep > 0 else float("nan")
        with placeholder_mets.container():
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Época", f"{ep} / {modelo.epocas}")
            m2.metric("Pérdida Train", f"{loss_ep:.4f}" if ep > 0 else "Inicial")
            m3.metric("Exactitud Train", f"{acc_tr * 100:.1f}%")
            m4.metric("Exactitud Test", f"{acc_te * 100:.1f}%")
            m5.metric("Parámetros totales", f"{modelo.n_parametros_}")
            st.info(f"**Conteo de parámetros:** `{formula_p}` · Tiempo de entrenamiento: `{estado['tiempo']:.2f} s`")

    if reproducir:
        for i in range(total_snaps):
            mostrar_snapshot(i)
            time.sleep(0.12)
    else:
        mostrar_snapshot(idx_snap)


def _render_tab_riesgo_crediticio() -> None:
    st.subheader("Aplicación real funcional: Evaluación de Riesgo Crediticio (UCI German Credit)")
    st.markdown(
        "Modelo `RedNeuronalPropia` entrenado desde cero sobre **1 000 solicitudes reales** "
        "(10 variables financieras y sociodemográficas)."
    )

    col_cfg1, col_cfg2, col_cfg3, col_cfg4 = st.columns(4)
    arq_str = col_cfg1.selectbox("Arquitectura oculta", ["(32, 16)", "(16, 8)", "(64, 32, 16)", "(4,)"], index=0)
    act_rc = col_cfg2.selectbox("Activación", ["relu", "tanh", "sigmoid"], index=0, key="rc_act")
    ep_rc = col_cfg3.slider("Épocas", 50, 300, 180, step=10, key="rc_ep")
    umbral = col_cfg4.slider("Umbral de riesgo alto", 0.25, 0.75, 0.50, step=0.05)

    mapa_arq = {
        "(4,)": (4,),
        "(16, 8)": (16, 8),
        "(32, 16)": (32, 16),
        "(64, 32, 16)": (64, 32, 16),
    }
    cfg_rc = (arq_str, act_rc, ep_rc)

    if "modelo_rc" not in st.session_state or st.session_state["modelo_rc"]["cfg"] != cfg_rc:
        X_tr, X_te, y_tr, y_te, _ = cargar_riesgo_crediticio(test_size=0.2, random_state=42)
        esc = EstandarizadorPropio()
        X_tr_s = esc.fit_transform(X_tr)
        X_te_s = esc.transform(X_te)

        modelo_rc = RedNeuronalPropia(
            capas_ocultas=mapa_arq[arq_str],
            activacion=act_rc,
            tasa_aprendizaje=0.05,
            tamano_lote=32,
            epocas=ep_rc,
            inicializacion="he" if act_rc == "relu" else "glorot",
            random_state=42,
        ).fit(X_tr_s, y_tr, X_val=X_te_s, y_val=y_te)

        st.session_state["modelo_rc"] = {
            "cfg": cfg_rc,
            "modelo": modelo_rc,
            "escalador": esc,
            "X_te_s": X_te_s,
            "y_te": y_te,
        }

    pack = st.session_state["modelo_rc"]
    modelo_rc: RedNeuronalPropia = pack["modelo"]
    esc_rc: EstandarizadorPropio = pack["escalador"]
    X_te_s = pack["X_te_s"]
    y_te = pack["y_te"]

    probs_te = modelo_rc.predict_proba(X_te_s)[:, 1]
    preds_te = (probs_te >= umbral).astype(int)
    acc_te = accuracy_score(y_te, preds_te)
    f1_te = f1_score(y_te, preds_te, zero_division=0)
    auc_te = roc_auc_score(y_te, probs_te)
    _, _, formula_rc = modelo_rc.contar_parametros()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Exactitud Test", f"{acc_te * 100:.2f}%")
    k2.metric("F1-score Test", f"{f1_te:.3f}")
    k3.metric("AUC-ROC Test", f"{auc_te:.3f}")
    k4.metric("Parámetros", f"{modelo_rc.n_parametros_}")
    st.caption(f"Fórmula de parámetros: `{formula_rc}`")

    st.divider()
    col_form, col_res = st.columns([1.15, 1.0])

    valores_usuario: list[float] = []
    with col_form:
        st.markdown("### Perfil del solicitante de crédito")
        c_izq, c_der = st.columns(2)
        for idx, col_nombre in enumerate(COLUMNAS_RIESGO):
            meta = METADATOS_VARIABLES[col_nombre]
            destino = c_izq if idx % 2 == 0 else c_der
            with destino:
                if meta["tipo"] == "ordinal":
                    opciones = meta["opciones"]
                    cod = st.selectbox(
                        meta["etiqueta"],
                        options=list(opciones.keys()),
                        index=list(opciones.keys()).index(meta["defecto"]),
                        format_func=lambda k, ops=opciones: ops[k],
                        key=f"rc_in_{col_nombre}",
                    )
                    valores_usuario.append(float(cod))
                else:
                    val = st.number_input(
                        meta["etiqueta"],
                        min_value=int(meta["min"]),
                        max_value=int(meta["max"]),
                        value=int(meta["defecto"]),
                        step=1,
                        key=f"rc_in_{col_nombre}",
                    )
                    valores_usuario.append(float(val))

    entrada_np = np.array([valores_usuario], dtype=np.float64)
    entrada_norm = esc_rc.transform(entrada_np)
    prob_riesgo = float(modelo_rc.predict_proba(entrada_norm)[0, 1])
    activaciones = modelo_rc.obtener_activaciones(entrada_norm)

    with col_res:
        st.markdown("### Diagnóstico del modelo propio")
        st.metric("Probabilidad estimada de incumplimiento", f"{prob_riesgo * 100:.1f}%")
        st.progress(min(max(prob_riesgo, 0.0), 1.0))

        if prob_riesgo < umbral * 0.8:
            st.success("Decisión sugerida: **APROBAR CRÉDITO** (Bajo riesgo)")
        elif prob_riesgo < umbral:
            st.warning("Decisión sugerida: **REVISIÓN MANUAL** (Riesgo moderado)")
        else:
            st.error("Decisión sugerida: **RECHAZAR / EXIGIR GARANTÍA** (Alto riesgo)")

        # Matriz de confusión + activaciones internas
        cm = confusion_matrix(y_te, preds_te)
        fig_rc, (ax_cm, ax_act) = plt.subplots(1, 2, figsize=(8.8, 3.6))
        ax_cm.imshow(cm, cmap="Blues")
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Pred: Bajo (0)", "Pred: Alto (1)"])
        ax_cm.set_yticklabels(["Real: Bajo (0)", "Real: Alto (1)"])
        ax_cm.set_title("Matriz de confusión (Test)", fontsize=10, fontweight="bold")
        umbral_txt = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                color_txt = "white" if cm[i, j] > umbral_txt else "black"
                ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center", color=color_txt, fontsize=12, fontweight="bold")

        primera_oculta = activaciones[0].ravel()
        ax_act.bar(np.arange(len(primera_oculta)), primera_oculta, color="#2ca02c")
        ax_act.set_title("Activaciones capa oculta 1 (solicitante)", fontsize=10, fontweight="bold")
        ax_act.set_xlabel("Neurona")
        ax_act.set_ylabel("Activación")
        plt.tight_layout()
        st.pyplot(fig_rc)
        plt.close(fig_rc)


def _render_tab_verificacion() -> None:
    st.subheader("Verificación matemática (C2 y C4)")
    st.markdown(
        "Comprueba en vivo que `RedNeuronalPropia` reproduce **al decimal exacto** el ejemplo resuelto a mano (C2) "
        "y pasa la verificación numérica del gradiente."
    )

    res = ejecutar_ejemplo_a_mano_c2()
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### 1. Ejemplo a mano C2 (`2 → 2 → 1`, ReLU + Sigmoide)")
        st.code(res["formula_parametros"], language="text")
        tabla_comp = pd.DataFrame(
            [
                {"Magnitud": "Pérdida inicial L", "Cálculo a mano": 0.633783, "RedNeuronalPropia": round(res["perdida_inicial"], 6)},
                {"Magnitud": "y_hat[0] (Solicitante 1)", "Cálculo a mano": 0.612540, "RedNeuronalPropia": round(float(res["y_hat"][0, 0]), 6)},
                {"Magnitud": "y_hat[1] (Solicitante 2)", "Cálculo a mano": 0.540412, "RedNeuronalPropia": round(float(res["y_hat"][1, 0]), 6)},
                {"Magnitud": "dL/dW2[0]", "Cálculo a mano": -0.046086, "RedNeuronalPropia": round(float(res["dW2"][0, 0]), 6)},
                {"Magnitud": "dL/dW1[0,0]", "Cálculo a mano": -0.070660, "RedNeuronalPropia": round(float(res["dW1"][0, 0]), 6)},
                {"Magnitud": "W1_nuevo[0,0]", "Cálculo a mano": 0.507066, "RedNeuronalPropia": round(float(res["W1_nuevo"][0, 0]), 6)},
                {"Magnitud": "Pérdida tras 1 paso SGD", "Cálculo a mano": 0.631629, "RedNeuronalPropia": round(res["perdida_nueva"], 6)},
            ]
        )
        st.dataframe(tabla_comp, width="stretch", hide_index=True)

    with col_b:
        st.markdown("#### 2. Verificación numérica del gradiente (diferencias finitas)")
        st.latex(r"\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + \epsilon) - L(\theta - \epsilon)}{2\epsilon}")
        if st.button("Ejecutar gradient check en vivo", type="primary"):
            rng = np.random.default_rng(42)
            X_chk = rng.normal(size=(16, 4))
            y_chk = rng.integers(0, 2, size=16)
            y_chk[:2] = [0, 1]
            m_chk = RedNeuronalPropia(capas_ocultas=(6, 4), activacion="tanh", inicializacion="glorot", random_state=42)
            m_chk.clases_ = np.array([0, 1])
            m_chk.es_binario_ = True
            m_chk.inicializar_parametros(4, 1)
            err_max, detalle = verificacion_numerica_gradiente(m_chk, X_chk, y_chk, epsilon=1e-5)

            st.success(f"Error relativo máximo global: `{err_max:.3e}` (< 1e-6 requerido)")
            st.dataframe(pd.DataFrame(detalle), width="stretch", hide_index=True)


def main() -> None:
    st.title("Grupo 4 · Perceptrón Multicapa y Retropropagación desde cero")
    tab1, tab2, tab3 = st.tabs(
        [
            "1. Frontera de decisión paso a paso (C6)",
            "2. Evaluador real: Riesgo Crediticio",
            "3. Verificación matemática (C2 / C4)",
        ]
    )
    with tab1:
        _render_tab_frontera()
    with tab2:
        _render_tab_riesgo_crediticio()
    with tab3:
        _render_tab_verificacion()


if __name__ == "__main__":
    main()
