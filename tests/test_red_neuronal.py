"""Pruebas unitarias completas (C4) para RedNeuronalPropia, preprocesamiento y caso real.

Organización de las pruebas:
1. Corrección matemática de gradientes (Gradient Checking numérico) y estabilidad numérica.
2. Arquitectura, dimensiones matriciales y fórmula exacta del conteo de parámetros.
3. Propiedades de probabilidad, umbral de decisión y etiquetas no estándar.
4. Convergencia en problemas no lineales (XOR) y multiclase real (Iris / Softmax).
5. Reproducibilidad con semilla, simetría en ceros y estandarización Z-score propia.
6. Historial para simulador, validación de errores e integración con Riesgo Crediticio.
"""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from datos.generar_datos import cargar_riesgo_crediticio
from src.modelo_propio import RedNeuronalPropia
from src.preprocesamiento import EstandarizadorPropio
from src.verificacion import verificacion_numerica_gradiente


# =============================================================================
# 1. Verificación matemática del gradiente y estabilidad numérica
# =============================================================================

@pytest.mark.parametrize("activacion", ["relu", "sigmoid", "tanh"])
@pytest.mark.parametrize("n_clases", [2, 3])
def test_gradient_check_numerico(activacion: str, n_clases: int) -> None:
    """Comprueba que backward coincide con diferencias finitas (error rel < 1e-6).

    Se cubren las tres activaciones ocultas (ReLU, Sigmoide, Tanh) tanto en
    salida binaria (Sigmoide + BCE) como multiclase (Softmax + entropía cruzada).
    """
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(12, 4))
    y = rng.integers(0, n_clases, size=12)
    # Garantizar presencia de todas las clases en el lote de prueba
    y[:n_clases] = np.arange(n_clases)

    modelo = RedNeuronalPropia(
        capas_ocultas=(5, 3),
        activacion=activacion,
        inicializacion="glorot",
        random_state=7,
    )
    modelo.clases_ = np.arange(n_clases)
    modelo.es_binario_ = n_clases == 2
    modelo.inicializar_parametros(4, 1 if n_clases == 2 else n_clases)

    error_rel, _ = verificacion_numerica_gradiente(modelo, X, y, epsilon=1e-5)
    assert error_rel < 1e-6


def test_estabilidad_numerica_sigmoide_y_softmax() -> None:
    """Valores extremos (-1000 a +1000) no deben producir NaN, Inf ni sumas distintas de 1."""
    z_extremo = np.array([[-1000.0, 0.0, 1000.0], [500.0, -500.0, 500.0]])

    sig = RedNeuronalPropia._sigmoide(z_extremo)
    assert np.all(np.isfinite(sig))
    assert np.all((sig >= 0.0) & (sig <= 1.0))

    soft = RedNeuronalPropia._softmax(z_extremo)
    assert np.all(np.isfinite(soft))
    assert np.all((soft >= 0.0) & (soft <= 1.0))
    assert np.allclose(np.sum(soft, axis=1), 1.0, atol=1e-9)


# =============================================================================
# 2. Dimensiones matriciales y conteo de parámetros
# =============================================================================

@pytest.mark.parametrize(
    ("capas_ocultas", "total_esperado"),
    [
        ((4,), (10 * 4 + 4) + (4 * 1 + 1)),                       # 49
        ((16, 8), (10 * 16 + 16) + (16 * 8 + 8) + (8 * 1 + 1)),   # 321
        ((32, 16, 8), 32 * 10 + 32 + 32 * 16 + 16 + 16 * 8 + 8 + 8 + 1),  # 1025
    ],
)
def test_dimensiones_y_conteo_parametros(capas_ocultas: tuple[int, ...], total_esperado: int) -> None:
    """Verifica formas de W^(l), b^(l) y coincidencia de contar_parametros() con la fórmula."""
    X = np.random.default_rng(1).normal(size=(20, 10))
    y = np.array([0, 1] * 10)

    modelo = RedNeuronalPropia(capas_ocultas=capas_ocultas, epocas=2, random_state=1).fit(X, y)

    arquitectura = [10, *capas_ocultas, 1]
    assert modelo.arquitectura_ == arquitectura
    for idx in range(len(arquitectura) - 1):
        assert modelo.pesos_[idx].shape == (arquitectura[idx], arquitectura[idx + 1])
        assert modelo.sesgos_[idx].shape == (1, arquitectura[idx + 1])

    total, detalle, formula = modelo.contar_parametros()
    suma_real = sum(w.size for w in modelo.pesos_) + sum(b.size for b in modelo.sesgos_)
    assert total == suma_real == total_esperado == modelo.n_parametros_
    assert len(detalle) == len(arquitectura) - 1
    assert str(total_esperado) in formula


# =============================================================================
# 3. Propiedades de probabilidades, umbral y etiquetas arbitrarias
# =============================================================================

def test_probabilidades_validas_y_umbral_decision() -> None:
    """Las probabilidades deben estar en [0, 1], sumar 1 y ser coherentes con predict()."""
    rng = np.random.default_rng(99)
    X = rng.normal(size=(30, 5))

    for n_clases in (2, 3):
        y = np.arange(30) % n_clases
        modelo = RedNeuronalPropia(capas_ocultas=(8,), epocas=10, random_state=99).fit(X, y)
        probs = modelo.predict_proba(X)
        assert probs.shape == (30, n_clases)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-9)

        if n_clases == 2:
            # Con umbral=0.0 todas las muestras se predicen como clase positiva (1);
            # con umbral=1.01 todas se predicen como clase negativa (0).
            assert np.all(modelo.predict(X, umbral=0.0) == 1)
            assert np.all(modelo.predict(X, umbral=1.01) == 0)
        else:
            assert np.array_equal(modelo.predict(X), modelo.clases_[np.argmax(probs, axis=1)])


@pytest.mark.parametrize("etiquetas", [[-1, 1], ["bajo", "alto"]])
def test_etiquetas_no_estandar(etiquetas: list) -> None:
    """fit(), predict() y paso_entrenamiento() deben soportar etiquetas distintas de 0/1."""
    rng = np.random.default_rng(15)
    X = rng.normal(size=(30, 3))
    y = np.array([etiquetas[0] if x[0] < 0 else etiquetas[1] for x in X])

    modelo = RedNeuronalPropia(capas_ocultas=(6,), epocas=15, random_state=15).fit(X, y)
    preds = modelo.predict(X)
    assert set(preds).issubset(set(etiquetas))

    paso = modelo.paso_entrenamiento(X[:4], y[:4])
    assert paso["perdida"] >= 0.0


# =============================================================================
# 4. Convergencia en problemas no lineales y multiclase
# =============================================================================

def test_convergencia_xor_y_disminucion_perdida() -> None:
    """Una red con capa oculta debe resolver XOR (no linealmente separable)."""
    rng = np.random.default_rng(42)
    X_base = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_base = np.array([0, 1, 1, 0])
    X = np.repeat(X_base, 25, axis=0) + rng.normal(0.0, 0.05, size=(100, 2))
    y = np.repeat(y_base, 25)

    esc = EstandarizadorPropio()
    X_norm = esc.fit_transform(X)

    modelo = RedNeuronalPropia(
        capas_ocultas=(8, 4),
        activacion="tanh",
        tasa_aprendizaje=0.1,
        tamano_lote=16,
        epocas=200,
        inicializacion="glorot",
        random_state=42,
    ).fit(X_norm, y)

    assert modelo.historial_perdida_[-1] < modelo.historial_perdida_[0]
    exactitud = np.mean(modelo.predict(X_norm) == y)
    assert exactitud >= 0.95


def test_convergencia_multiclase_iris() -> None:
    """Verifica el modo multiclase (Softmax + entropía cruzada categórica) en Iris."""
    iris = load_iris()
    X_tr, X_te, y_tr, y_te = train_test_split(
        iris.data, iris.target, test_size=0.2, stratify=iris.target, random_state=42
    )
    esc = EstandarizadorPropio()
    X_tr_s = esc.fit_transform(X_tr)
    X_te_s = esc.transform(X_te)

    modelo = RedNeuronalPropia(
        capas_ocultas=(16, 8),
        activacion="relu",
        tasa_aprendizaje=0.05,
        tamano_lote=16,
        epocas=250,
        inicializacion="he",
        random_state=42,
    ).fit(X_tr_s, y_tr)

    probs = modelo.predict_proba(X_te_s)
    assert probs.shape == (len(y_te), 3)
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-9)
    assert modelo.historial_perdida_[-1] < modelo.historial_perdida_[0]
    assert np.mean(modelo.predict(X_te_s) == y_te) >= 0.90


# =============================================================================
# 5. Reproducibilidad, simetría en ceros y preprocesamiento propio
# =============================================================================

def test_reproducibilidad_y_simetria_ceros() -> None:
    """Misma semilla produce pesos idénticos; inicializar en ceros impide romper simetría."""
    rng = np.random.default_rng(10)
    X = rng.normal(size=(40, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    m1 = RedNeuronalPropia(capas_ocultas=(6,), epocas=10, random_state=123).fit(X, y)
    m2 = RedNeuronalPropia(capas_ocultas=(6,), epocas=10, random_state=123).fit(X, y)
    for w1, w2 in zip(m1.pesos_, m2.pesos_):
        assert np.array_equal(w1, w2)

    m_ceros = RedNeuronalPropia(
        capas_ocultas=(4,),
        activacion="sigmoid",
        inicializacion="ceros",
        tasa_aprendizaje=0.1,
        epocas=15,
        random_state=123,
    ).fit(X, y)
    # Todas las neuronas de la capa oculta reciben el mismo gradiente -> columnas idénticas
    W1 = m_ceros.pesos_[0]
    for col in range(1, W1.shape[1]):
        assert np.allclose(W1[:, 0], W1[:, col], atol=1e-12)


def test_estandarizador_propio_zscore_y_columna_constante() -> None:
    """EstandarizadorPropio centra a media 0, std 1 y protege columnas de varianza cero."""
    X = np.array([[10.0, 5.0], [20.0, 5.0], [30.0, 5.0]])
    esc = EstandarizadorPropio()

    with pytest.raises(RuntimeError):
        esc.transform(X)

    X_norm = esc.fit_transform(X)
    assert np.all(np.isfinite(X_norm))
    assert np.isclose(np.mean(X_norm[:, 0]), 0.0, atol=1e-12)
    assert np.isclose(np.std(X_norm[:, 0]), 1.0, atol=1e-12)
    # La columna constante (std == 0) queda en cero tras restar su media
    assert np.allclose(X_norm[:, 1], 0.0, atol=1e-12)


# =============================================================================
# 6. Historial, validación de errores e integración con Riesgo Crediticio real
# =============================================================================

def test_snapshots_validacion_y_activaciones() -> None:
    """Verifica snapshots por época, métricas de validación y lectura de activaciones."""
    rng = np.random.default_rng(5)
    X_tr = rng.normal(size=(24, 2))
    y_tr = (X_tr[:, 0] > 0).astype(int)
    X_val = rng.normal(size=(10, 2))
    y_val = (X_val[:, 0] > 0).astype(int)

    modelo = RedNeuronalPropia(
        capas_ocultas=(4, 3),
        epocas=10,
        guardar_snapshots=True,
        intervalo_snapshot=2,
        random_state=5,
    ).fit(X_tr, y_tr, X_val=X_val, y_val=y_val)

    epocas_guardadas = [ep for ep, _, _ in modelo.historial_pesos_]
    assert epocas_guardadas == [0, 2, 4, 6, 8, 10]
    assert len(modelo.historial_perdida_) == 10
    assert len(modelo.historial_perdida_val_) == 10
    assert len(modelo.historial_exactitud_val_) == 10

    probs_ep0 = modelo.predecir_proba_con_pesos(
        X_tr, modelo.historial_pesos_[0][1], modelo.historial_pesos_[0][2]
    )
    assert probs_ep0.shape == (24, 2)

    acts = modelo.obtener_activaciones(X_val)
    assert [a.shape for a in acts] == [(10, 4), (10, 3), (10, 1)]


def test_manejo_errores_hiperparametros_y_estado() -> None:
    """Debe lanzar excepciones claras ante configuraciones inválidas o uso sin fit()."""
    with pytest.raises(ValueError):
        RedNeuronalPropia(activacion="inexistente")
    with pytest.raises(ValueError):
        RedNeuronalPropia(inicializacion="inexistente")
    with pytest.raises(ValueError):
        RedNeuronalPropia(tasa_aprendizaje=-0.1)
    with pytest.raises(ValueError):
        RedNeuronalPropia(tamano_lote=0)
    with pytest.raises(ValueError):
        RedNeuronalPropia(epocas=0)

    modelo = RedNeuronalPropia()
    with pytest.raises(RuntimeError):
        modelo.predict(np.zeros((2, 2)))
    with pytest.raises(RuntimeError):
        modelo.predict_proba(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        modelo.fit(np.zeros((5, 2)), np.zeros(4))
    with pytest.raises(ValueError):
        modelo.fit(np.zeros((5, 2)), np.zeros(5))  # Una sola clase


def test_integracion_dataset_real_riesgo_crediticio() -> None:
    """Prueba de integración offline sobre el CSV real UCI Statlog German Credit."""
    X_tr, X_te, y_tr, y_te, columnas = cargar_riesgo_crediticio(test_size=0.2, random_state=42)
    assert X_tr.shape == (800, 10)
    assert X_te.shape == (200, 10)
    assert len(columnas) == 10

    esc = EstandarizadorPropio()
    X_tr_s = esc.fit_transform(X_tr)
    X_te_s = esc.transform(X_te)

    modelo = RedNeuronalPropia(
        capas_ocultas=(16, 8),
        activacion="relu",
        tasa_aprendizaje=0.05,
        tamano_lote=64,
        epocas=60,
        inicializacion="he",
        random_state=42,
    ).fit(X_tr_s, y_tr, X_val=X_te_s, y_val=y_te)

    assert modelo.n_parametros_ == 321
    assert modelo.historial_perdida_[-1] < modelo.historial_perdida_[0]
    acc_test = float(np.mean(modelo.predict(X_te_s) == y_te))
    assert acc_test > 0.70
