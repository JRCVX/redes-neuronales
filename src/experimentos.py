"""Experimentos controlados (C5) del Grupo 4 sobre Riesgo Crediticio real.

Cada experimento:
- Parte de una pregunta clara.
- Modifica una sola variable independiente a la vez.
- Se repite con 5 semillas fijas: [42, 123, 456, 789, 2026].
- Reporta media y desviación estándar en tablas CSV y figuras PNG (300 DPI).
"""

from __future__ import annotations

from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from datos.generar_datos import cargar_riesgo_crediticio
from src.modelo_propio import RedNeuronalPropia
from src.preprocesamiento import EstandarizadorPropio

SEMILLAS = [42, 123, 456, 789, 2026]
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
DIR_RESULTADOS = RAIZ_PROYECTO / "resultados"
DIR_FIGURAS = DIR_RESULTADOS / "figuras"


def _evaluar_configuracion(
    etiqueta: str,
    kwargs_modelo: dict[str, object],
    semillas: list[int] = SEMILLAS,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Ejecuta una configuración sobre todas las semillas y retorna corridas + curvas."""
    filas: list[dict[str, float | int | str]] = []
    curvas_loss_train: list[list[float]] = []
    curvas_loss_test: list[list[float]] = []
    curvas_acc_train: list[list[float]] = []
    curvas_acc_test: list[list[float]] = []

    for semilla in semillas:
        X_train, X_test, y_train, y_test, _ = cargar_riesgo_crediticio(
            test_size=0.2, random_state=semilla
        )
        escalador = EstandarizadorPropio()
        X_train_s = escalador.fit_transform(X_train)
        X_test_s = escalador.transform(X_test)

        modelo = RedNeuronalPropia(random_state=semilla, **kwargs_modelo)
        t0 = time.perf_counter()
        modelo.fit(X_train_s, y_train, X_val=X_test_s, y_val=y_test)
        duracion = time.perf_counter() - t0

        probs_test = modelo.predict_proba(X_test_s)[:, 1]
        pred_test = modelo.predict(X_test_s)
        pred_train = modelo.predict(X_train_s)

        acc_train = float(accuracy_score(y_train, pred_train))
        acc_test = float(accuracy_score(y_test, pred_test))
        f1_test = float(f1_score(y_test, pred_test, zero_division=0))
        try:
            auc_test = float(roc_auc_score(y_test, probs_test))
        except ValueError:
            auc_test = 0.5
        loss_test = float(modelo.historial_perdida_val_[-1])

        filas.append(
            {
                "configuracion": etiqueta,
                "semilla": semilla,
                "n_parametros": modelo.n_parametros_,
                "exactitud_train": acc_train,
                "exactitud_test": acc_test,
                "brecha_sobreajuste": acc_train - acc_test,
                "f1_test": f1_test,
                "auc_roc_test": auc_test,
                "perdida_test": loss_test,
                "tiempo_s": duracion,
            }
        )
        curvas_loss_train.append(modelo.historial_perdida_)
        curvas_loss_test.append(modelo.historial_perdida_val_)
        curvas_acc_train.append(modelo.historial_exactitud_)
        curvas_acc_test.append(modelo.historial_exactitud_val_)

    df_corridas = pd.DataFrame(filas)
    curvas = {
        "loss_train": np.array(curvas_loss_train),
        "loss_test": np.array(curvas_loss_test),
        "acc_train": np.array(curvas_acc_train),
        "acc_test": np.array(curvas_acc_test),
    }
    return df_corridas, curvas


def _resumir_experimento(df_corridas: pd.DataFrame) -> pd.DataFrame:
    """Agrupa corridas por configuración calculando media, DE y texto media ± DE."""
    metricas = [
        "exactitud_train",
        "exactitud_test",
        "brecha_sobreajuste",
        "f1_test",
        "auc_roc_test",
        "perdida_test",
        "tiempo_s",
    ]
    registros: list[dict[str, object]] = []
    for cfg, grupo in df_corridas.groupby("configuracion", sort=False):
        fila: dict[str, object] = {
            "configuracion": cfg,
            "n_parametros": int(grupo["n_parametros"].iloc[0]),
        }
        for m in metricas:
            media = float(grupo[m].mean())
            de = float(grupo[m].std(ddof=1))
            fila[f"{m}_media"] = media
            fila[f"{m}_de"] = de
            fila[f"{m}_fmt"] = f"{media:.4f} ± {de:.4f}"
        registros.append(fila)
    return pd.DataFrame(registros)


def _graficar_experimento(
    curvas_por_cfg: dict[str, dict[str, np.ndarray]],
    resumen: pd.DataFrame,
    titulo: str,
    ruta_png: Path,
    modo_barras: str = "f1_y_acc",
) -> None:
    """Genera figura doble (curvas de pérdida + barras comparativas con DE)."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ejes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    colores = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]

    # Panel izquierdo: pérdida de prueba por época (media ± 1 DE)
    ax0 = ejes[0]
    for i, (cfg, c) in enumerate(curvas_por_cfg.items()):
        loss = c["loss_test"]
        epocas = np.arange(1, loss.shape[1] + 1)
        media = np.mean(loss, axis=0)
        de = np.std(loss, axis=0, ddof=1)
        color = colores[i % len(colores)]
        ax0.plot(epocas, media, label=cfg, color=color, linewidth=2.0)
        ax0.fill_between(epocas, media - de, media + de, color=color, alpha=0.15)

    ax0.set_title("Curva de pérdida en prueba (media ± 1 DE)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Época")
    ax0.set_ylabel("Entropía cruzada binaria")
    ax0.legend(frameon=True, fontsize=9)

    # Panel derecho: comparación final
    ax1 = ejes[1]
    etiquetas = resumen["configuracion"].tolist()
    x = np.arange(len(etiquetas))
    ancho = 0.35

    if modo_barras == "train_vs_test":
        m1, d1, lbl1 = "exactitud_train_media", "exactitud_train_de", "Exactitud Train"
        m2, d2, lbl2 = "exactitud_test_media", "exactitud_test_de", "Exactitud Test"
        titulo_der = "Capacidad vs. Sobreajuste (Train frente a Test)"
        ylim_inf = 0.5
    else:
        m1, d1, lbl1 = "exactitud_test_media", "exactitud_test_de", "Exactitud Test"
        m2, d2, lbl2 = "f1_test_media", "f1_test_de", "F1-score Test"
        titulo_der = "Desempeño en prueba (media ± 1 DE)"
        ylim_inf = 0.0

    ax1.bar(
        x - ancho / 2,
        resumen[m1],
        ancho,
        yerr=resumen[d1],
        capsize=4,
        label=lbl1,
        color="#1f77b4",
        alpha=0.9,
    )
    ax1.bar(
        x + ancho / 2,
        resumen[m2],
        ancho,
        yerr=resumen[d2],
        capsize=4,
        label=lbl2,
        color="#ff7f0e",
        alpha=0.9,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(etiquetas, rotation=12, ha="right", fontsize=9)
    ax1.set_ylim(ylim_inf, 1.05)
    ax1.set_ylabel("Puntuación")
    ax1.set_title(titulo_der, fontsize=11, fontweight="bold")
    ax1.legend(frameon=True, fontsize=9)

    fig.suptitle(titulo, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    ruta_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_png, bbox_inches="tight")
    plt.close(fig)


def ejecutar_todos_los_experimentos() -> dict[str, pd.DataFrame]:
    """Ejecuta E1..E5, guarda tablas CSV y gráficas PNG, y retorna los resúmenes."""
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    DIR_FIGURAS.mkdir(parents=True, exist_ok=True)

    especificaciones = [
        {
            "id": "e1",
            "nombre": "E1: Función de activación (Sigmoide vs. Tanh vs. ReLU)",
            "archivo_png": "exp1_activacion.png",
            "modo_barras": "f1_y_acc",
            "configs": [
                ("Sigmoide", {"capas_ocultas": (32, 16, 8), "activacion": "sigmoid", "tasa_aprendizaje": 0.05, "tamano_lote": 32, "epocas": 200, "inicializacion": "glorot"}),
                ("Tanh", {"capas_ocultas": (32, 16, 8), "activacion": "tanh", "tasa_aprendizaje": 0.05, "tamano_lote": 32, "epocas": 200, "inicializacion": "glorot"}),
                ("ReLU", {"capas_ocultas": (32, 16, 8), "activacion": "relu", "tasa_aprendizaje": 0.05, "tamano_lote": 32, "epocas": 200, "inicializacion": "glorot"}),
            ],
        },
        {
            "id": "e2",
            "nombre": "E2: Tasa de aprendizaje (baja vs. adecuada vs. alta)",
            "archivo_png": "exp2_tasa_aprendizaje.png",
            "modo_barras": "f1_y_acc",
            "configs": [
                ("lr = 0.001 (baja)", {"capas_ocultas": (32, 16), "activacion": "relu", "tasa_aprendizaje": 0.001, "tamano_lote": 32, "epocas": 200, "inicializacion": "he"}),
                ("lr = 0.05 (adecuada)", {"capas_ocultas": (32, 16), "activacion": "relu", "tasa_aprendizaje": 0.05, "tamano_lote": 32, "epocas": 200, "inicializacion": "he"}),
                ("lr = 1.5 (alta)", {"capas_ocultas": (32, 16), "activacion": "relu", "tasa_aprendizaje": 1.5, "tamano_lote": 32, "epocas": 200, "inicializacion": "he"}),
            ],
        },
        {
            "id": "e3",
            "nombre": "E3: Tamaño del mini-lote (8 vs. 32 vs. 128 vs. completo)",
            "archivo_png": "exp3_mini_lote.png",
            "modo_barras": "f1_y_acc",
            "configs": [
                ("Lote = 8", {"capas_ocultas": (32, 16), "activacion": "relu", "tasa_aprendizaje": 0.05, "tamano_lote": 8, "epocas": 200, "inicializacion": "he"}),
                ("Lote = 32", {"capas_ocultas": (32, 16), "activacion": "relu", "tasa_aprendizaje": 0.05, "tamano_lote": 32, "epocas": 200, "inicializacion": "he"}),
                ("Lote = 128", {"capas_ocultas": (32, 16), "activacion": "relu", "tasa_aprendizaje": 0.05, "tamano_lote": 128, "epocas": 200, "inicializacion": "he"}),
                ("Lote completo (800)", {"capas_ocultas": (32, 16), "activacion": "relu", "tasa_aprendizaje": 0.05, "tamano_lote": 800, "epocas": 200, "inicializacion": "he"}),
            ],
        },
        {
            "id": "e4",
            "nombre": "E4: Capas y neuronas frente a sobreajuste",
            "archivo_png": "exp4_arquitectura_sobreajuste.png",
            "modo_barras": "train_vs_test",
            "configs": [
                ("Pequeña (4,)", {"capas_ocultas": (4,), "activacion": "relu", "tasa_aprendizaje": 0.05, "tamano_lote": 32, "epocas": 250, "inicializacion": "he"}),
                ("Mediana (16, 8)", {"capas_ocultas": (16, 8), "activacion": "relu", "tasa_aprendizaje": 0.05, "tamano_lote": 32, "epocas": 250, "inicializacion": "he"}),
                ("Grande (64, 32, 16)", {"capas_ocultas": (64, 32, 16), "activacion": "relu", "tasa_aprendizaje": 0.05, "tamano_lote": 32, "epocas": 250, "inicializacion": "he"}),
            ],
        },
        {
            "id": "e5",
            "nombre": "E5: Inicialización de pesos",
            "archivo_png": "exp5_inicializacion.png",
            "modo_barras": "f1_y_acc",
            "configs": [
                ("Ceros", {"capas_ocultas": (32, 16), "activacion": "relu", "tasa_aprendizaje": 0.05, "tamano_lote": 32, "epocas": 200, "inicializacion": "ceros"}),
                ("Aleatoria grande", {"capas_ocultas": (32, 16), "activacion": "relu", "tasa_aprendizaje": 0.05, "tamano_lote": 32, "epocas": 200, "inicializacion": "aleatoria_grande"}),
                ("Glorot / Xavier", {"capas_ocultas": (32, 16), "activacion": "relu", "tasa_aprendizaje": 0.05, "tamano_lote": 32, "epocas": 200, "inicializacion": "glorot"}),
                ("He normal", {"capas_ocultas": (32, 16), "activacion": "relu", "tasa_aprendizaje": 0.05, "tamano_lote": 32, "epocas": 200, "inicializacion": "he"}),
            ],
        },
    ]

    resumenes: dict[str, pd.DataFrame] = {}
    t_inicio_total = time.perf_counter()

    for esp in especificaciones:
        t0 = time.perf_counter()
        dfs = []
        curvas_cfg: dict[str, dict[str, np.ndarray]] = {}
        for etiqueta, kwargs in esp["configs"]:
            df_c, curvas = _evaluar_configuracion(etiqueta, kwargs)
            dfs.append(df_c)
            curvas_cfg[etiqueta] = curvas

        df_total = pd.concat(dfs, ignore_index=True)
        resumen = _resumir_experimento(df_total)
        resumen.to_csv(DIR_RESULTADOS / f"tabla_{esp['id']}.csv", index=False, encoding="utf-8")
        _graficar_experimento(
            curvas_cfg,
            resumen,
            esp["nombre"],
            DIR_FIGURAS / esp["archivo_png"],
            modo_barras=esp["modo_barras"],
        )
        resumenes[esp["id"]] = resumen
        print(f"[{esp['id'].upper()}] Completado en {time.perf_counter() - t0:.2f} s")

    print(f"Tiempo total de los 5 experimentos: {time.perf_counter() - t_inicio_total:.2f} s")
    return resumenes


if __name__ == "__main__":
    ejecutar_todos_los_experimentos()
