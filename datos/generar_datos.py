"""Carga offline del dataset real de Riesgo Crediticio y generadores 2D de control."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

RUTA_CSV_RIESGO = Path(__file__).resolve().parent / "riesgo_crediticio.csv"

COLUMNAS_RIESGO = [
    "estado_cuenta_corriente",
    "duracion_meses",
    "historial_crediticio",
    "monto_credito",
    "ahorros",
    "antiguedad_empleo",
    "tasa_cuota_ingreso",
    "edad",
    "creditos_existentes",
    "vivienda",
]

METADATOS_VARIABLES = {
    "estado_cuenta_corriente": {
        "etiqueta": "Estado de cuenta corriente",
        "tipo": "ordinal",
        "opciones": {
            0: "Saldo negativo (< 0 DM)",
            1: "Saldo bajo (0 a 200 DM)",
            2: "Saldo alto (>= 200 DM)",
            3: "Sin cuenta corriente",
        },
        "defecto": 1,
    },
    "duracion_meses": {
        "etiqueta": "Plazo del crédito (meses)",
        "tipo": "numerico",
        "min": 4,
        "max": 72,
        "defecto": 24,
    },
    "historial_crediticio": {
        "etiqueta": "Historial crediticio previo",
        "tipo": "ordinal",
        "opciones": {
            0: "Sin créditos previos / todos pagados",
            1: "Todos pagados en este banco",
            2: "Créditos actuales al día",
            3: "Retrasos previos en pagos",
            4: "Cuenta crítica / otros créditos",
        },
        "defecto": 2,
    },
    "monto_credito": {
        "etiqueta": "Monto solicitado (DM)",
        "tipo": "numerico",
        "min": 250,
        "max": 18500,
        "defecto": 3000,
    },
    "ahorros": {
        "etiqueta": "Nivel de ahorros / reservas",
        "tipo": "ordinal",
        "opciones": {
            0: "Sin ahorros conocidos",
            1: "Menos de 100 DM",
            2: "Entre 100 y 500 DM",
            3: "Entre 500 y 1000 DM",
            4: "Mayor o igual a 1000 DM",
        },
        "defecto": 1,
    },
    "antiguedad_empleo": {
        "etiqueta": "Antigüedad en el empleo actual",
        "tipo": "ordinal",
        "opciones": {
            0: "Desempleado",
            1: "Menos de 1 año",
            2: "1 a 4 años",
            3: "4 a 7 años",
            4: "7 años o más",
        },
        "defecto": 2,
    },
    "tasa_cuota_ingreso": {
        "etiqueta": "Nivel de carga cuota / ingreso (1 bajo - 4 alto)",
        "tipo": "numerico",
        "min": 1,
        "max": 4,
        "defecto": 3,
    },
    "edad": {
        "etiqueta": "Edad del solicitante (años)",
        "tipo": "numerico",
        "min": 19,
        "max": 75,
        "defecto": 33,
    },
    "creditos_existentes": {
        "etiqueta": "Créditos existentes en el banco",
        "tipo": "numerico",
        "min": 1,
        "max": 4,
        "defecto": 1,
    },
    "vivienda": {
        "etiqueta": "Situación de vivienda",
        "tipo": "ordinal",
        "opciones": {
            0: "Alquilada",
            1: "Gratuita / familiar",
            2: "Propia",
        },
        "defecto": 2,
    },
}


def cargar_riesgo_crediticio(
    test_size: float = 0.2, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Carga el CSV real offline de Riesgo Crediticio y realiza split estratificado."""
    if not RUTA_CSV_RIESGO.exists():
        raise FileNotFoundError(
            f"No se encontró {RUTA_CSV_RIESGO} en la carpeta datos/."
        )
    df = pd.read_csv(RUTA_CSV_RIESGO)
    X = df[COLUMNAS_RIESGO].to_numpy(dtype=np.float64)
    y = df["riesgo_alto"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, list(COLUMNAS_RIESGO)


def cargar_riesgo_crediticio_2d(
    test_size: float = 0.2, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Proyección 2D real (duracion_meses, monto_credito) para el simulador visual."""
    if not RUTA_CSV_RIESGO.exists():
        raise FileNotFoundError(f"No se encontró {RUTA_CSV_RIESGO}.")
    df = pd.read_csv(RUTA_CSV_RIESGO)
    cols = ["duracion_meses", "monto_credito"]
    X = df[cols].to_numpy(dtype=np.float64)
    y = df["riesgo_alto"].to_numpy(dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, cols


def generar_xor(
    n_muestras: int = 400, ruido: float = 0.15, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Genera el problema clásico no linealmente separable XOR en 2D."""
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-1.0, 1.0, size=(n_muestras, 2))
    y = ((X[:, 0] * X[:, 1]) < 0).astype(int)
    X = X + rng.normal(0.0, ruido, size=X.shape)
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=random_state)


def generar_espirales(
    n_por_clase: int = 150, ruido: float = 0.2, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Genera dos espirales entrelazadas (clasificación binaria altamente no lineal)."""
    rng = np.random.default_rng(random_state)
    theta = np.sqrt(rng.uniform(0.0, 1.0, size=n_por_clase)) * 2.5 * np.pi

    r_a = 2.0 * theta + np.pi
    x_a = np.column_stack([np.cos(theta) * r_a, np.sin(theta) * r_a])
    x_a += rng.normal(0.0, ruido * 2.0, size=x_a.shape)

    r_b = -2.0 * theta - np.pi
    x_b = np.column_stack([np.cos(theta) * r_b, np.sin(theta) * r_b])
    x_b += rng.normal(0.0, ruido * 2.0, size=x_b.shape)

    X = np.vstack([x_a, x_b])
    y = np.hstack([np.zeros(n_por_clase, dtype=int), np.ones(n_por_clase, dtype=int)])
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=random_state)


def generar_moons(
    n_muestras: int = 400, ruido: float = 0.2, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Genera dos medias lunas entrelazadas mediante sklearn.datasets.make_moons."""
    X, y = make_moons(n_samples=n_muestras, noise=ruido, random_state=random_state)
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=random_state)
