"""
validation/proudman_exact.py
============================
Solucion EXACTA del problema de Proudman lineal en fondo plano, con arranque
subito, para un perfil de presion de forma arbitraria.

PROBLEMA
--------
SWE lineales 1D, profundidad constante h, sin friccion ni Coriolis:

    d_t eta + h d_x u = 0,      d_t u + g d_x eta = -(1/rho) d_x P,

con P = dP f(x - x0 - U t) encendida de golpe en t = 0 sobre fluido en reposo
(eta = u = 0). Eliminando u:

    d_tt eta - c^2 d_xx eta = (h/rho) d_xx P,      c = sqrt(g h).

SOLUCION (d'Alembert)
---------------------
Particular estacionaria + ondas libres que anulan el dato inicial. Con
eta_IB = -dP/(rho g) y F = U/c:

    eta/eta_IB =   f(x - x0 - U t) / (1 - F^2)
                 - f(x - x0 - c t) / (2 (1 - F))
                 - f(x - x0 + c t) / (2 (1 + F))

El primer termino es la respuesta LIGADA (la teoria estacionaria 1/|1-F^2|);
los otros dos son las ondas LIBRES emitidas por el arranque, una hacia
delante y otra hacia atras.

LIMITE EN RESONANCIA (F = 1). El primer par de terminos diverge por separado
pero su suma tiene limite regular:

    eta/eta_IB = (c t / 2) f'(x - x0 - c t) + f(x - x0 - c t)/4
                 - f(x - x0 + c t)/4

es decir, crecimiento LINEAL con la distancia recorrida D = U t, con tasa
(1/2) max|f'|. Para la gaussiana de semiancho sigma y D/sigma = 40 (el canal
del Paper 1) el maximo vale 12.283.

ALCANCE. Es la solucion del problema LINEAL en un dominio INFINITO. El solver
resuelve las ecuaciones no lineales en un dominio finito con fronteras
transmisivas: la comparacion es valida mientras eps * A << 1, con
eps = eta_IB / h, y mientras las ondas libres no hayan rebotado en la
frontera. Ninguna de las dos condiciones se comprueba aqui: las comprueba
quien compara.

Ningun dato fisico vive aqui: U, c y el perfil se pasan explicitamente.
"""

from __future__ import annotations

import numpy as np

from forcing.shapes import PressureShape, get_shape

__all__ = ["proudman_flat_exact", "proudman_flat_exact_amplification"]

# Por debajo de esta distancia a F = 1 se usa la forma limite. La forma
# general es numericamente estable hasta |F - 1| ~ 1e-10 (la cancelacion
# pierde unas cinco cifras con D/L_p ~ 40), asi que el umbral no introduce
# error apreciable.
_TOL_RESONANCIA = 1e-12


def proudman_flat_exact(x: np.ndarray, t: float, storm_speed: float,
                        wave_speed: float, length: float,
                        shape: str | PressureShape = "gaussian",
                        x0: float = 0.0) -> np.ndarray:
    """
    eta(x, t) / eta_IB para el problema lineal en fondo plano.

    Parametros
    ----------
    x           : posiciones [m].
    t           : tiempo desde el arranque [s], t >= 0.
    storm_speed : U [m/s], velocidad de la perturbacion.
    wave_speed  : c = sqrt(g h) [m/s].
    length      : L_p [m], escala del perfil.
    shape       : forma ('gaussian' | 'jump') o un PressureShape.
    x0          : posicion del perfil en t = 0 [m].
    """
    if t < 0.0:
        raise ValueError("t debe ser no negativo.")
    if storm_speed <= 0.0 or wave_speed <= 0.0:
        raise ValueError("U y c deben ser positivas.")
    forma = get_shape(shape) if isinstance(shape, str) else shape
    f, df = forma.profile, forma.derivative

    x = np.asarray(x, dtype=float)
    U, c = float(storm_speed), float(wave_speed)
    F = U / c
    xi_u = x - x0 - U * t
    xi_mas = x - x0 - c * t
    xi_menos = x - x0 + c * t

    if abs(F - 1.0) < _TOL_RESONANCIA:
        return ((c * t / 2.0) * df(xi_mas, length) + f(xi_mas, length) / 4.0
                - f(xi_menos, length) / 4.0)

    return (f(xi_u, length) / (1.0 - F * F)
            - f(xi_mas, length) / (2.0 * (1.0 - F))
            - f(xi_menos, length) / (2.0 * (1.0 + F)))


def proudman_flat_exact_amplification(froude: float, distance_over_length: float,
                                      shape: str | PressureShape = "gaussian",
                                      points_per_length: int = 400,
                                      margin_lengths: float = 12.0) -> float:
    """
    A = max_x |eta| / |eta_IB| en el instante en que la perturbacion ha
    recorrido D = distance_over_length * L_p desde el arranque.

    Se evalua en unidades de L_p (L_p = 1, U = 1, c = 1/F): A solo depende de
    F, de D/L_p y de la forma. La malla de evaluacion cubre las tres ondas con
    `margin_lengths` de holgura y `points_per_length` puntos por L_p; con 400
    el maximo queda resuelto mejor que 1e-5 relativo (lo comprueba un test).
    """
    if froude <= 0.0 or distance_over_length < 0.0:
        raise ValueError("F > 0 y D >= 0.")
    U, c = 1.0, 1.0 / froude
    t = distance_over_length / U
    alcance = max(U, c) * t + margin_lengths
    n = int(2.0 * alcance * points_per_length) + 1
    x = np.linspace(-alcance, alcance, n)
    eta = proudman_flat_exact(x, t, U, c, 1.0, shape=shape, x0=0.0)
    return float(np.max(np.abs(eta)))
