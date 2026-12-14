# Grupo 4 · Perceptrón Multicapa (MLP) y Retropropagación desde cero

Proyecto de fin de ciclo — **Base de Conocimiento** (Carrera de Software, Séptimo Semestre · ESPOCH).

Implementación desde cero en NumPy de la clase `RedNeuronalPropia` con entrenamiento mediante descenso por gradiente estocástico (SGD) por mini-lotes, verificación matemática exacta (ejemplo a mano y *gradient checking* numérico), cinco experimentos controlados sobre un caso real de **evaluación de riesgo crediticio**, y simulador interactivo en **Streamlit**.

---

## Caso real implementado

- **Dataset:** *Statlog (German Credit Data)* — UCI Machine Learning Repository (1 000 solicitudes reales de crédito bancario: 700 de bajo riesgo y 300 de alto riesgo).
- **Modo offline:** los datos preprocesados residen en `datos/riesgo_crediticio.csv`, por lo que todo el proyecto se ejecuta **sin conexión a internet** y en menos de 2 minutos.
- **Conjuntos 2D de control:** `XOR`, `make_moons` y `espirales`, además de la proyección 2D real (`duracion_meses` vs. `monto_credito`), disponibles para la visualización paso a paso de fronteras de decisión no lineales.

---

## Estructura del repositorio

```text
grupo4_mlp_riesgo_crediticio/
├── README.md
├── requirements.txt
├── datos/
│   ├── __init__.py
│   ├── riesgo_crediticio.csv        # Dataset real offline (1000 x 11)
│   └── generar_datos.py             # Carga estratificada y generadores 2D
├── src/
│   ├── modelo_propio.py             # Clase RedNeuronalPropia (C3) — puro NumPy
│   ├── preprocesamiento.py          # EstandarizadorPropio y one-hot en NumPy
│   ├── verificacion.py              # Verificación numérica del gradiente y ejemplo C2
│   └── experimentos.py              # Los 5 experimentos controlados con 5 semillas (C5)
├── tests/
│   ├── test_ejemplo_mano.py         # Reproducción exacta del ejemplo a mano C2 (C4)
│   └── test_red_neuronal.py         # Pruebas unitarias de propiedades e interfaz (C4)
├── notebooks/
│   ├── experimentos.ipynb           # Cuaderno ejecutable con resultados de C5
│   └── demo.ipynb                   # Cuaderno ágil para demostración en defensa
├── simulador/
│   └── app.py                       # Simulador interactivo en Streamlit (C6)
├── resultados/
│   ├── tabla_e1.csv ... tabla_e5.csv
│   └── figuras/exp1_*.png ... exp5_*.png
└── presentacion/                    # Diapositivas de la defensa (máx. 15)
```

---

## Instalación

Requisitos: Python 3.10+ (probado en Python 3.14.7).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Comandos de ejecución

### 1. Ejecutar el simulador interactivo (un solo comando)

```powershell
streamlit run simulador/app.py
```

### 2. Ejecutar verificación matemática y pruebas unitarias (C4)

```powershell
pytest -v
```

### 3. Ejecutar los 5 experimentos controlados (C5)

```powershell
python -m src.experimentos
```

### 4. Abrir los cuadernos Jupyter

- `notebooks/demo.ipynb`: demostración rápida en vivo para la defensa.
- `notebooks/experimentos.ipynb`: informe ejecutable de los 5 experimentos con media y desviación estándar.

---

## Integrantes y roles (Grupo 4)

| Integrante | Rol en el proyecto | Componentes / Entregables |
|---|---|---|
| **Jhonny** | Documentación e integración | Resumen, Referencias (formato IEEE) y Anexo (roles, aportes y enlace al repositorio) |
| **Daryend** | Descripción y usos del modelo | Introducción y Descripción y usos del modelo (C1) |
| **Alex** | Fundamento matemático | Fundamento teórico y ejemplo resuelto a mano (C2) |
| **Bryan** | Metodología y conclusiones | Metodología CRISP-ML(Q), Discusión y conclusiones |
| **Gabriel** | Implementación y simulador | Clase `RedNeuronalPropia` desde cero (C3) y Simulador interactivo en Streamlit (C6) |
| **Jeremy** | Verificación y experimentación | Verificación matemática, pruebas unitarias (C4) y Experimentos con semillas (C5) |
