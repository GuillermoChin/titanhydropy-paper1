"""
forcing/shaped_pressure.py
==========================
Perturbacion de presion 1D de forma arbitraria que se traslada a velocidad
constante. Satisface el protocolo `PressureField` de core.solver_base.

        P(x, t) = p0 + dP * r(t) * f(x - x0 - U t)

con f un perfil de forcing/shapes.py. Con la forma 'gaussian' reproduce bit a
bit a forcing.atmospheric.MovingGaussianPressure (lo comprueba un test), de
modo que los barridos usan una sola clase para las dos formas sin cambiar la
del Paper 1.

Convencion de signo, la de forcing/atmospheric.py:
    dP > 0 -> ALTA presion -> depresion de la superficie libre.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from constants.titan_params import TITAN
from forcing.atmospheric import _ramp
from forcing.shapes import PressureShape, get_shape

__all__ = ["MovingShapedPressure"]


@dataclass
class MovingShapedPressure:
    """
    Parametros
    ----------
    amplitude : dP [Pa]. Positivo = alta presion.
    length    : L_p [m], escala horizontal del perfil.
    speed     : U [m/s].
    shape     : nombre de la forma ('gaussian' | 'jump').
    x0        : posicion del perfil en t = 0 [m] (centro de la gaussiana o
                borde delantero del escalon).
    t_ramp    : rampa temporal de encendido [s]; 0 = arranque subito.
    p0        : presion de fondo [Pa]. Solo su gradiente entra en las
                ecuaciones; se mantiene por coherencia dimensional.
    """
    amplitude: float
    length: float
    speed: float
    shape: str = "gaussian"
    x0: float = 0.0
    t_ramp: float = 0.0
    p0: float = TITAN.p_surface

    def __post_init__(self) -> None:
        self._shape: PressureShape = get_shape(self.shape)
        if self.length <= 0.0:
            raise ValueError("length (L_p) debe ser positiva.")

    def center(self, t: float) -> float:
        """Posicion de referencia del perfil en el instante t [m]."""
        return self.x0 + self.speed * t

    def profile(self, x: np.ndarray, t: float) -> np.ndarray:
        """Perfil adimensional f(x - x0 - U t), sin rampa temporal."""
        xi = np.asarray(x, dtype=float) - self.center(t)
        return self._shape.profile(xi, self.length)

    def evaluate(self, x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
        return self.p0 + self.amplitude * _ramp(t, self.t_ramp) * \
            self.profile(x, t)
