"""Paquete principal del Grupo 4: Perceptrón Multicapa y Retropropagación desde cero."""

from src.modelo_propio import RedNeuronalPropia
from src.preprocesamiento import EstandarizadorPropio, codificar_one_hot

__all__ = ["RedNeuronalPropia", "EstandarizadorPropio", "codificar_one_hot"]
