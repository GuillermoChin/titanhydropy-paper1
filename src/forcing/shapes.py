"""
forcing/shapes.py
=================
Perfiles ADIMENSIONALES f(xi) de las perturbaciones de presion que viajan.

Un perfil es la forma de la perturbacion, normalizada a amplitud unidad, en la
coordenada que viaja con ella, xi = x - x0 - U t. La presion es

        P(x, t) = p0 + dP * f(xi)

y la escala horizontal del forzamiento, L_p, entra solo a traves de f. Este
modulo es la FUENTE UNICA de esos perfiles: el forzamiento que se le pasa al
solver y la solucion analitica de validation/proudman_exact.py los importan
de aqui, de modo que no pueden discrepar en la forma.

Dos formas:

  * 'gaussian': f = exp(-xi^2 / (2 L_p^2)). L_p es el semiancho sigma, la
    misma escala que usa el Paper 1 y la que define la ventana de la respuesta
    ligada (+-3 L_p).

  * 'jump': escalon de presion con subida de MEDIO COSENO de longitud L_p,
    analogo de un frente de racha. f = 0 por delante del frente (xi >= 0),
    f = 1 por detras (xi <= -L_p) y entre ambos
        f = (1 - cos(pi xi / L_p)) / 2.
    Es C^1: la derivada se anula en los dos extremos de la subida. Una rampa
    lineal tendria esquinas (f'' con deltas) que degradan el orden de
    convergencia del esquema justo donde se genera la onda.

Todas las funciones son puras y vectorizadas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

__all__ = ["gaussian_profile", "gaussian_profile_derivative",
           "jump_profile", "jump_profile_derivative",
           "PressureShape", "SHAPES", "get_shape"]


def gaussian_profile(xi: np.ndarray, length: float) -> np.ndarray:
    """Perfil gaussiano exp(-xi^2/(2 L^2)). Misma expresion que el Paper 1."""
    arg = np.asarray(xi, dtype=float) / length
    return np.exp(-0.5 * arg * arg)


def gaussian_profile_derivative(xi: np.ndarray, length: float) -> np.ndarray:
    """Derivada df/dxi del perfil gaussiano."""
    xi = np.asarray(xi, dtype=float)
    return -(xi / (length * length)) * gaussian_profile(xi, length)


def jump_profile(xi: np.ndarray, length: float) -> np.ndarray:
    """
    Escalon con subida de medio coseno: 0 por delante (xi >= 0), 1 por detras
    (xi <= -L) y (1 - cos(pi xi / L)) / 2 en la subida.
    """
    xi = np.asarray(xi, dtype=float)
    subida = 0.5 * (1.0 - np.cos(np.pi * xi / length))
    return np.where(xi >= 0.0, 0.0, np.where(xi <= -length, 1.0, subida))


def jump_profile_derivative(xi: np.ndarray, length: float) -> np.ndarray:
    """Derivada df/dxi del escalon: (pi / 2L) sin(pi xi / L) en la subida."""
    xi = np.asarray(xi, dtype=float)
    d = 0.5 * np.pi / length * np.sin(np.pi * xi / length)
    return np.where((xi < 0.0) & (xi > -length), d, 0.0)


@dataclass(frozen=True)
class PressureShape:
    """
    Forma de perturbacion: perfil, derivada y metadatos.

    `max_slope_times_length` es max|f'| * L_p, adimensional. Gobierna la tasa
    de crecimiento resonante en F = 1 (la amplitud crece como
    (D / 2) * max|f'| con la distancia recorrida D), asi que a igual Lambda la
    forma importa: por eso la forma es un factor de los barridos y no un
    detalle.

    `window_offset` es el centro de la ventana de la respuesta ligada respecto
    de la posicion de referencia del perfil, en unidades de L_p: 0
    para la gaussiana (su centro) y -1/2 para el escalon (el punto medio de la
    subida, donde f' es maxima y se genera la respuesta).

    `support` es el intervalo de xi/L_p fuera del cual el perfil es constante
    (a 1e-15 para la gaussiana). Sirve para comprobar que el forzamiento
    inicial cabe entero sobre el tramo plano de entrada.
    """
    name: str
    profile: Callable[[np.ndarray, float], np.ndarray]
    derivative: Callable[[np.ndarray, float], np.ndarray]
    max_slope_times_length: float
    description: str
    window_offset: float
    support: tuple[float, float]


SHAPES: dict[str, PressureShape] = {
    "gaussian": PressureShape(
        name="gaussian",
        profile=gaussian_profile,
        derivative=gaussian_profile_derivative,
        max_slope_times_length=float(np.exp(-0.5)),
        description="Gaussian, L_p = sigma (half-width)",
        window_offset=0.0,
        support=(-8.3, 8.3),         # exp(-8.3^2/2) < 1e-14
    ),
    "jump": PressureShape(
        name="jump",
        profile=jump_profile,
        derivative=jump_profile_derivative,
        max_slope_times_length=0.5 * np.pi,
        description="Pressure jump with half-cosine rise over L_p",
        window_offset=-0.5,
        support=(-1.0, 0.0),
    ),
}


def get_shape(name: str) -> PressureShape:
    """Devuelve la forma por nombre; falla con mensaje claro si no existe."""
    try:
        return SHAPES[name]
    except KeyError:
        raise ValueError(f"Forma desconocida {name!r}; "
                         f"disponibles: {sorted(SHAPES)}") from None
