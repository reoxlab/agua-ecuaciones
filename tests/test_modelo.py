"""Pruebas del modelo SPH de «agua-ecuaciones».

Verifican el núcleo Wendland C2, la densidad inicial, que el frente
avanza y choca, que la salpicadura supera la columna inicial y que la
densidad se mantiene casi constante. Simulado con Python/Numba.
"""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import modelo  # noqa: E402


@pytest.fixture(scope="module")
def simulacion():
    """Corre una simulación corta compartida por las pruebas físicas.

    Parámetros: ninguno.
    Devuelve: el dict de modelo.simular() hasta 1,1 s (impacto y chorro).
    """
    return modelo.simular(t_total=1.1)


def test_nucleo_normalizado():
    """El núcleo Wendland C2 integra aproximadamente 1 en el plano.

    Parámetros: ninguno.
    Devuelve: nada; afirma la integral numérica en [0,95, 1,05].
    """
    rs = np.linspace(0, 2 * modelo.H_SUAVIZADO, 4001)
    valores = np.array([modelo.nucleo_y_gradiente(r, 0.0)[0] for r in rs])
    integral = np.trapezoid(valores * 2 * math.pi * rs, rs)
    assert 0.95 < integral < 1.05


def test_nucleo_soporte_compacto():
    """Fuera de 2h el núcleo y su gradiente son cero.

    Parámetros: ninguno.
    Devuelve: nada.
    """
    w, dwx, dwy = modelo.nucleo_y_gradiente(3 * modelo.H_SUAVIZADO, 0.0)
    assert (w, dwx, dwy) == (0.0, 0.0, 0.0)


def test_particulas_y_columna():
    """La columna inicial tiene el tamaño y la altura declarados.

    Parámetros: ninguno.
    Devuelve: nada; N fluido entre 2.400 y 2.900 y altura ≈ h0.
    """
    pos, es_fluida = modelo.crear_particulas()
    fluidas = pos[es_fluida]
    assert 2400 < len(fluidas) < 2900
    assert abs(fluidas[:, 1].max() - modelo.ALTO_COLUMNA) < modelo.DX
    assert abs(fluidas[:, 0].max() - modelo.ANCHO_COLUMNA) < modelo.DX


def test_presion_tait():
    """La presión de Tait es cero en ρ0 y crece al comprimir.

    Parámetros: ninguno.
    Devuelve: nada.
    """
    p = modelo.presion_tait(np.array([900.0, 1000.0, 1010.0, 1050.0]))
    assert p[0] == 0.0 and p[1] == 0.0
    assert 0 < p[2] < p[3]


def test_frente_avanza_y_choca(simulacion):
    """El frente corre por el suelo y llega a la pared derecha.

    Parámetros: simulacion, fixture de 1,1 s.
    Devuelve: nada; frente final junto a la pared y velocidad en rango.
    """
    frente = modelo.posicion_frente(simulacion["posiciones"])
    assert frente[0] < modelo.ANCHO_COLUMNA + 0.02
    assert frente.max() > modelo.ANCHO - 0.05
    datos = modelo.medir(simulacion)
    assert 1.6 < datos["velocidad_frente_ms"] < 2.9
    assert datos["error_frente_pct"] < 35.0


def test_salpicadura_supera_columna(simulacion):
    """El chorro junto a la pared supera la altura inicial h0.

    Parámetros: simulacion, fixture de 1,1 s.
    Devuelve: nada; salpicadura robusta entre h0 y 2,6·h0.
    """
    datos = modelo.medir(simulacion)
    assert modelo.ALTO_COLUMNA < datos["altura_salpicadura_m"] < 2.6 * modelo.ALTO_COLUMNA


def test_densidad_casi_constante_y_finita(simulacion):
    """Sin NaN y con variación de densidad media pequeña (WCSPH sano).

    Parámetros: simulacion, fixture de 1,1 s.
    Devuelve: nada.
    """
    assert np.isfinite(simulacion["posiciones"]).all()
    datos = modelo.medir(simulacion)
    assert datos["variacion_densidad_media_pct"] < 5.0


def test_reproducible():
    """Dos corridas cortas idénticas dan el mismo estado (sin azar).

    Parámetros: ninguno.
    Devuelve: nada; posiciones finales bit a bit iguales.
    """
    a = modelo.simular(t_total=0.05)
    b = modelo.simular(t_total=0.05)
    assert np.array_equal(a["posiciones"], b["posiciones"])
