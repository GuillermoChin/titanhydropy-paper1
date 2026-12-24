"""
Perfiles de presion y solucion exacta del problema de Proudman lineal.

La solucion de d'Alembert es la referencia contra la que se verifica el
solver en F0. Antes de usarla como referencia hay que comprobar que es
solucion: que cumple la ecuacion de ondas forzada, el dato inicial, los
limites conocidos y la continuidad en F = 1. Eso es lo que hace este fichero.
"""

from __future__ import annotations

import numpy as np
import pytest

from forcing.atmospheric import MovingGaussianPressure
from forcing.shaped_pressure import MovingShapedPressure
from forcing.shapes import SHAPES, get_shape, jump_profile
from validation.proudman_exact import (proudman_flat_exact,
                                       proudman_flat_exact_amplification)

FORMAS = tuple(SHAPES)


# ---------------------------------------------------------------------------
# Perfiles
# ---------------------------------------------------------------------------
def test_la_gaussiana_generica_reproduce_bit_a_bit_la_del_paper1():
    """El forzamiento nuevo no puede alterar ni un bit del caso del Paper 1."""
    x = np.linspace(-2.0e5, 8.0e5, 4001)
    nueva = MovingShapedPressure(amplitude=100.0, length=1.0e4, speed=14.7,
                                 shape="gaussian", x0=5.0e4)
    vieja = MovingGaussianPressure(amplitude=100.0, sigma=1.0e4, speed=14.7,
                                   x0=5.0e4)
    for t in (0.0, 1234.5, 27000.0):
        assert np.array_equal(nueva.evaluate(x, x, t), vieja.evaluate(x, x, t))


def test_el_escalon_vale_cero_delante_uno_detras_y_medio_en_el_centro():
    L = 3.0
    assert jump_profile(np.array([0.0, 5.0]), L).tolist() == [0.0, 0.0]
    assert jump_profile(np.array([-L, -10.0]), L).tolist() == [1.0, 1.0]
    assert jump_profile(np.array([-L / 2]), L)[0] == pytest.approx(0.5)


@pytest.mark.parametrize("forma", FORMAS)
def test_la_derivada_de_cada_perfil_es_la_de_su_perfil(forma):
    s = get_shape(forma)
    L = 2.0
    xi = np.linspace(-6.0, 6.0, 2401)
    h = 1e-6
    fd = (s.profile(xi + h, L) - s.profile(xi - h, L)) / (2 * h)
    # Cota del error de la diferencia centrada. Para un perfil C^2 es
    # O(h^2); el escalon es solo C^1 (f'' salta en xi = 0 y xi = -L), y en
    # los nodos que caen justo en esas esquinas el error es O(h max|f''|).
    # max|f''| = pi^2 / (2 L^2) para el escalon y 1/L^2 para la gaussiana.
    max_f2 = (np.pi ** 2 / (2 * L * L)) if forma == "jump" else 1.0 / (L * L)
    cota = h * max_f2 + 1e-9          # + redondeo ~ eps / h
    assert np.max(np.abs(fd - s.derivative(xi, L))) < cota
    # max|f'| * L declarado coincide con el medido
    fino = np.linspace(-6.0, 6.0, 200001)
    medido = np.max(np.abs(s.derivative(fino, L))) * L
    assert medido == pytest.approx(s.max_slope_times_length, rel=1e-6)


def test_el_escalon_es_c1_sin_salto_de_derivada_en_los_bordes():
    L = 1.0
    for borde in (0.0, -L):
        izq = get_shape("jump").derivative(np.array([borde - 1e-9]), L)[0]
        der = get_shape("jump").derivative(np.array([borde + 1e-9]), L)[0]
        assert abs(izq) < 1e-8 and abs(der) < 1e-8


# ---------------------------------------------------------------------------
# La solucion exacta es solucion
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("forma", FORMAS)
@pytest.mark.parametrize("F", (0.6, 0.97, 1.0, 1.04, 1.3))
def test_cumple_la_ecuacion_de_ondas_forzada(forma, F):
    """
    En variables normalizadas eta' = eta/eta_IB, con P = dP f:
        eta'_tt - c^2 eta'_xx = -c^2 f''(x - x0 - U t).
    Se comprueba el residuo con diferencias centradas de cuarto orden.
    """
    s = get_shape(forma)
    U, L = 1.0, 1.0
    c = U / F
    x = np.linspace(-15.0, 25.0, 801)
    t, h = 7.3, 1e-2

    def eta(xx, tt):
        return proudman_flat_exact(xx, tt, U, c, L, shape=forma, x0=0.0)

    def d2(fun, z, paso):
        return (-fun(z + 2 * paso) + 16 * fun(z + paso) - 30 * fun(z)
                + 16 * fun(z - paso) - fun(z - 2 * paso)) / (12 * paso * paso)

    ett = d2(lambda tt: eta(x, tt), t, h)
    exx = d2(lambda xx: eta(xx, t), x, h)
    fxx = d2(lambda xx: s.profile(xx - U * t, L), x, h)
    residuo = ett - c * c * exx + c * c * fxx
    escala = np.max(np.abs(ett)) + 1.0
    # el escalon tiene f'' discontinua en los bordes de la subida: alli la
    # diferencia finita no converge, asi que se excluyen sus vecindades
    if forma == "jump":
        bordes = []
        for vel in (U, c, -c):
            for b in (0.0, -L):
                bordes.append(b + vel * t)
        lejos = np.all([np.abs(x - b) > 5 * h for b in bordes], axis=0)
        residuo = residuo[lejos]
    assert np.max(np.abs(residuo)) / escala < 1e-5


@pytest.mark.parametrize("forma", FORMAS)
@pytest.mark.parametrize("F", (0.5, 1.0, 1.2))
def test_cumple_el_dato_inicial_de_reposo(forma, F):
    x = np.linspace(-20.0, 20.0, 1601)
    e0 = proudman_flat_exact(x, 0.0, 1.0, 1.0 / F, 1.0, shape=forma)
    assert np.max(np.abs(e0)) < 1e-14
    # d eta / dt = 0 en t = 0 (fluido en reposo: u = 0)
    h = 1e-5
    de = proudman_flat_exact(x, h, 1.0, 1.0 / F, 1.0, shape=forma) / h
    assert np.max(np.abs(de)) < 1e-3


def test_la_respuesta_ligada_tiende_a_la_teoria_estacionaria():
    """Lejos de F = 1, separadas las ondas libres, queda 1/(1 - F^2)."""
    for F in (0.5, 0.8, 1.5):
        U, c = 1.0, 1.0 / F
        t = 200.0
        x = np.linspace(U * t - 3.0, U * t + 3.0, 601)
        e = proudman_flat_exact(x, t, U, c, 1.0, shape="gaussian")
        assert np.max(np.abs(e)) == pytest.approx(1.0 / abs(1.0 - F * F),
                                                  rel=1e-6)


@pytest.mark.parametrize("forma", FORMAS)
def test_es_continua_en_resonancia(forma):
    a0 = proudman_flat_exact_amplification(1.0, 40.0, shape=forma)
    for dF in (1e-7, -1e-7):
        a = proudman_flat_exact_amplification(1.0 + dF, 40.0, shape=forma)
        assert a == pytest.approx(a0, rel=1e-4)


@pytest.mark.parametrize("forma", FORMAS)
def test_en_resonancia_crece_linealmente_con_tasa_medio_max_pendiente(forma):
    """A(D) ~ (D/2) max|f'|: la pendiente en D lo fija la forma."""
    s = get_shape(forma)
    a1 = proudman_flat_exact_amplification(1.0, 40.0, shape=forma)
    a2 = proudman_flat_exact_amplification(1.0, 80.0, shape=forma)
    tasa = (a2 - a1) / 40.0
    assert tasa == pytest.approx(0.5 * s.max_slope_times_length, rel=2e-3)


def test_valor_en_la_configuracion_del_paper1():
    """
    Canal del Paper 1: gaussiana, D/sigma = 400 km / 10 km = 40, F = 1. Es el
    valor contra el que se contrasta su extrapolacion de Richardson.
    """
    a = proudman_flat_exact_amplification(1.0, 40.0, shape="gaussian")
    assert a == pytest.approx(12.2827, abs=2e-4)


def test_la_malla_de_evaluacion_resuelve_el_maximo():
    for forma in FORMAS:
        a = proudman_flat_exact_amplification(0.97, 30.0, shape=forma)
        b = proudman_flat_exact_amplification(0.97, 30.0, shape=forma,
                                              points_per_length=1600)
        assert a == pytest.approx(b, rel=1e-5)
