"""
utils/track_runner.py
=====================
Integrador 1D que mide, paso a paso, las metricas de respuesta ligada sobre una
perturbacion que viaja. No toca la numerica: usa NativeFVMSolver tal cual y
solo LEE su estado publico.

METRICAS
------------------
* A_track (PRINCIPAL): maximo en el tiempo de la respuesta LIGADA,

      A_track = max_t  max_{|x - x_c(t)| <= k L_p} |zeta(x, t)| / |zeta_IB|

  con k = 3 por defecto, la ventana estandar de respuesta ligada. Es la cantidad que gobiernan
  delta, Lambda y s*: la onda que viaja pegada al forzamiento. Excluye por
  construccion la onda libre de arranque cuando ya se ha separado.

* A_costa (SECUNDARIA): maximo en el tiempo de |zeta| en la celda del borde
  somero que se indique (envolvente euleriana en ese punto).

* Envolvente euleriana max_t |zeta(x, t)| en todo el dominio, para figuras y
  para diagnostico.

Ademas guarda, si se piden, instantaneas del campo en tiempos dados: es lo
que permite comparar el CAMPO completo contra la solucion exacta, no solo su
maximo.

La ventana se define sobre la posicion de referencia del forzamiento,
`forcing.pressure.center(t)`: el centro de la gaussiana o el borde delantero
del escalon. Para el escalon la ventana se desplaza L_p/2 hacia atras, al
centro de la subida, que es donde se genera la respuesta.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.native_fvm import NativeFVMSolver
from core.solver_base import Domain, ForcingBundle, SolverConfig, State

__all__ = ["TrackResult", "run_tracked"]


@dataclass
class TrackResult:
    """Resultado de una corrida con seguimiento de la perturbacion."""
    zeta_final: np.ndarray
    t_final: float
    n_steps: int
    bound_max: float            # max_t max_ventana |zeta| [m]
    bound_max_time: float       # instante en que se alcanza [s]
    bound_max_x: float          # posicion en que se alcanza [m]
    envelope: np.ndarray        # max_t |zeta(x)| [m]
    edge_max: float | None      # max_t |zeta| en la celda del borde [m]
    snapshots: dict = field(default_factory=dict)   # t -> zeta
    diagnostics: dict = field(default_factory=dict)
    # Serie temporal de la respuesta ligada, un valor por paso: instante,
    # centro de la ventana y max |zeta| en ella (nan si la ventana estaba
    # vacia). Permite evaluar A_track en cualquier posicion de la tormenta,
    # p. ej. a la entrada y a la salida de un tramo.
    bound_series_t: np.ndarray = field(default_factory=lambda: np.empty(0))
    bound_series_xc: np.ndarray = field(default_factory=lambda: np.empty(0))
    bound_series_amp: np.ndarray = field(default_factory=lambda: np.empty(0))


def run_tracked(domain: Domain, initial: State, forcing: ForcingBundle,
                config: SolverConfig, t_end: float, length: float,
                window_lengths: float = 3.0, window_offset: float = 0.0,
                edge_index: int | None = None,
                snapshot_times: tuple[float, ...] = (),
                interior: np.ndarray | None = None,
                fluid=None, g: float | None = None,
                order: int = 2, limiter: str = "minmod") -> TrackResult:
    """
    Integra hasta t_end y devuelve las metricas.

    length         : L_p [m], escala de la ventana.
    window_offset  : desplazamiento del centro de la ventana respecto de
                     center(t), en unidades de L_p (-0.5 para el escalon).
    edge_index     : celda donde se mide A_costa (None = no se mide).
    snapshot_times : tiempos en que se guarda zeta; el paso se recorta para
                     caer exactamente en ellos.
    interior       : mascara booleana de celdas validas para la ventana y la
                     envolvente (excluye margenes junto a las fronteras).
    limiter        : limitador del motor nativo. 'minmod' es el de
                     produccion del Paper 1; 'mc' es la alternativa TVD que
                     su compuerta de orden formal tambien valido. Es un
                     parametro del constructor del solver, no un cambio de su
                     codigo.
    """
    if forcing.pressure is None or not hasattr(forcing.pressure, "center"):
        raise ValueError("El forzamiento de presion debe exponer center(t).")
    if limiter not in ("minmod", "mc"):
        raise ValueError("Solo 'minmod' o 'mc': 'none' no es TVD y esta "
                         "prohibido fuera del test de orden.")
    kwargs = {} if fluid is None else {"fluid": fluid}
    solver = NativeFVMSolver(g=g, order=order, limiter=limiter, **kwargs)
    solver.initialize(domain, initial, forcing, config)

    x = np.asarray(domain.x, dtype=float)
    mask = np.ones_like(x, dtype=bool) if interior is None else \
        np.asarray(interior, dtype=bool)
    if not np.any(mask):
        raise ValueError("La mascara interior esta vacia.")
    semi = window_lengths * length
    pendientes = sorted(float(t) for t in snapshot_times if t <= t_end)

    envolvente = np.zeros_like(x)
    mejor, mejor_t, mejor_x = -1.0, 0.0, float("nan")
    borde = 0.0 if edge_index is not None else None
    fotos: dict[float, np.ndarray] = {}
    ventanas_vacias = 0
    serie_t: list[float] = []
    serie_xc: list[float] = []
    serie_amp: list[float] = []

    def mide() -> None:
        # Coste por paso O(N) solo en |zeta| y la envolvente; la ventana se
        # recorta con searchsorted (x es creciente) y cuesta O(ventana).
        nonlocal mejor, mejor_t, mejor_x, borde, ventanas_vacias
        st = solver.state
        az = np.abs(st.zeta)
        np.maximum(envolvente, az, out=envolvente)
        xc = forcing.pressure.center(st.t) + window_offset * length
        i0 = int(np.searchsorted(x, xc - semi, side="left"))
        i1 = int(np.searchsorted(x, xc + semi, side="right"))
        sub = np.where(mask[i0:i1], az[i0:i1], -1.0)
        serie_t.append(st.t)
        serie_xc.append(xc)
        if sub.size and sub.max() >= 0.0:
            i = i0 + int(np.argmax(sub))
            serie_amp.append(float(az[i]))
            if az[i] > mejor:
                mejor, mejor_t, mejor_x = float(az[i]), st.t, float(x[i])
        else:
            serie_amp.append(float("nan"))
            ventanas_vacias += 1
        if borde is not None:
            borde = max(borde, float(az[edge_index]))

    mide()
    while solver.state.t < t_end:
        t = solver.state.t
        dt = solver.compute_stable_dt()
        if config.max_dt is not None:
            dt = min(dt, config.max_dt)
        dt = min(dt, t_end - t)
        if pendientes and t + dt >= pendientes[0]:
            dt = pendientes[0] - t
        if dt <= 0.0:
            if pendientes and t >= pendientes[0]:
                fotos[pendientes.pop(0)] = solver.state.zeta.copy()
                continue
            break
        solver.step(dt)
        mide()
        if pendientes and abs(solver.state.t - pendientes[0]) <= 1e-9 * \
                max(1.0, pendientes[0]):
            fotos[pendientes.pop(0)] = solver.state.zeta.copy()

    if mejor < 0.0:
        raise RuntimeError("La ventana de la respuesta ligada nunca contuvo "
                           "celdas validas: A_track no esta definida.")
    envolvente[~mask] = 0.0          # la envolvente solo vale en el interior
    diag = solver.diagnostics()
    diag["empty_windows"] = ventanas_vacias
    return TrackResult(zeta_final=solver.state.zeta, t_final=solver.state.t,
                       n_steps=diag["n_steps"], bound_max=mejor,
                       bound_max_time=mejor_t, bound_max_x=mejor_x,
                       envelope=envolvente, edge_max=borde,
                       snapshots=fotos, diagnostics=diag,
                       bound_series_t=np.asarray(serie_t),
                       bound_series_xc=np.asarray(serie_xc),
                       bound_series_amp=np.asarray(serie_amp))
