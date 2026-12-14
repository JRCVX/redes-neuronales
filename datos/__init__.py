"""Módulo de carga y generación de datos (100 % offline)."""

from datos.generar_datos import (
    COLUMNAS_RIESGO,
    METADATOS_VARIABLES,
    cargar_riesgo_crediticio,
    cargar_riesgo_crediticio_2d,
    generar_espirales,
    generar_moons,
    generar_xor,
)

__all__ = [
    "COLUMNAS_RIESGO",
    "METADATOS_VARIABLES",
    "cargar_riesgo_crediticio",
    "cargar_riesgo_crediticio_2d",
    "generar_espirales",
    "generar_moons",
    "generar_xor",
]
