"""
reproduce_revision.py — Paper 1: experiments added in the major revision
=======================================================================
Secciones nuevas de la reproduccion del Paper 1, importadas por run_all.py.
Cada funcion devuelve un dict que va a numbers.json bajo una clave propia; las
claves de la version anterior no se tocan.

Modos (los decide run_all.py):
  * completo (por defecto): todas las secciones. Regenera todas las figuras y
    todos los resultados de simulacion del articulo revisado.
  * rapido (--quick): solo las secciones baratas, con los MISMOS valores que en
    el modo completo; las demas se omiten (el README las lista).

Comentarios en espanol; texto de las figuras en ingles. El modelo es
determinista: no usa numeros aleatorios.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

from constants.titan_params import (DEFAULT_FLUID,
                                    DENSITY_SENSITIVITY_RANGE,
                                    N_MANNING_ALTO, N_MANNING_BAJO,
                                    TITAN, audit_provenance, inverse_barometer,
                                    resonant_depth)
from core.boundary import NG
from core.native_fvm import NativeFVMSolver
from core.native_fvm2d import NativeFVMSolver2D
from core.solver_base import Domain, ForcingBundle, SolverConfig, State
from domain.geometry import flat_channel, quiescent_state, step_state
from domain.geometry2d import (bumpy_basin, gaussian_surface_state_2d,
                               quiescent_state_2d,
                               transverse_invariant_channel)
from forcing.atmospheric import (MovingGaussianPressure,
                                 MovingGaussianPressure2D,
                                 MovingPressureFront2D)
from forcing.friction import LinearFriction, ManningFriction
from forcing.shaped_pressure import MovingShapedPressure
from physics.proudman import (amplification_from_field,
                              atmospheric_froude, bound_amplification,
                              proudman_amplification, resonance_speed)
from utils.runners import run_to
from utils.track_runner import run_tracked
from validation.analytic import dam_break_exact
from validation.conservation import ConservationMonitor
from validation.mms import default_mms_1d, default_mms_2d
from validation.proudman_exact import (proudman_flat_exact,
                                       proudman_flat_exact_amplification)

# manuscript_figures.py vive junto a este fichero. Se anade al FINAL de
# sys.path: no debe tapar ningun modulo de src/.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parent))
import manuscript_figures as mf  # noqa: E402

# Canal de produccion del Paper 1 (identico a SW de run_all.py)
SW = dict(L=6.0e5, DEPTH=160.0, DP=100.0, SIGMA=1.0e4, X0=5.0e4,
          D=4.0e5, MARGEN=2.0e4, CFL=0.45)
TRANS = {"west": "transmissive", "east": "transmissive"}
REFL1 = {"west": "reflective", "east": "reflective"}
CERRADA = {"west": "reflective", "east": "reflective",
           "south": "reflective", "north": "reflective"}
FRANJA = 0.08         # semiancho relativo de la franja resonante de la rampa
NIVELES = (750, 1500, 3000, 6000, 12000)
AMPLITUDES = (0.01, 1.0, 50.0, 100.0, -100.0)
_T0 = time.monotonic()


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def log(msg: str) -> None:
    """Linea con marca de tiempo y tiempo transcurrido, volcada al instante."""
    dt = int(time.monotonic() - _T0)
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [+{dt // 3600:02d}:"
          f"{dt % 3600 // 60:02d}:{dt % 60:02d}] {msg}", flush=True)


def _guardar_fig(fig, path: Path) -> None:
    """PNG a 300 dpi + PDF sin sello temporal (como run_all.py)."""
    import matplotlib.pyplot as plt
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)
    log(f"[figura] {path.name} (+ .pdf)")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _richardson(a) -> dict:
    """Richardson con DIFERENCIAS ABSOLUTAS sobre los tres ultimos niveles."""
    d = np.abs(np.diff(np.asarray(a, dtype=float)))
    razon = float(d[-2] / d[-1])
    return {"abs_diffs": d.tolist(),
            "pairwise_ratios": (d[:-1] / d[1:]).tolist(), "ratio": razon,
            "order": float(np.log2(razon)),
            "A_inf": float(a[-1] + d[-1] / (razon - 1.0))}


def _a_exacta() -> float:
    return float(proudman_flat_exact_amplification(
        1.0, SW["D"] / SW["SIGMA"], shape="gaussian"))


# ---------------------------------------------------------------------------
# 1D: pico en F = 1 contra la solucion exacta lineal
# ---------------------------------------------------------------------------
def _pico(nx: int, dp: float, limiter: str = "minmod") -> dict:
    """Canal de produccion a F = 1; metrica del paper (max |zeta| interior en
    t_final) y error frente a la solucion exacta lineal."""
    c = resonance_speed(SW["DEPTH"])
    dom = flat_channel(SW["L"], nx, SW["DEPTH"])
    pres = MovingShapedPressure(amplitude=dp, length=SW["SIGMA"], speed=c,
                                shape="gaussian", x0=SW["X0"])
    interior = (dom.x > SW["MARGEN"]) & (dom.x < SW["L"] - SW["MARGEN"])
    r = run_tracked(dom, quiescent_state(dom),
                    ForcingBundle(pressure=pres, coriolis_enabled=False),
                    SolverConfig(cfl=SW["CFL"], bc=TRANS),
                    t_end=SW["D"] / c, length=SW["SIGMA"],
                    window_lengths=3.0, interior=interior, order=2,
                    limiter=limiter)
    eta_ib = inverse_barometer(dp)
    z = r.zeta_final[interior] / eta_ib
    return {"nx": nx, "dx_m": SW["L"] / nx,
            "sigma_over_dx": SW["SIGMA"] / (SW["L"] / nx),
            "delta_p": dp, "limiter": limiter, "n_steps": r.n_steps,
            "A_final": float(np.max(np.abs(z))),
            "A_track": r.bound_max / abs(eta_ib)}


def exp_escalera_pico() -> dict:
    """Escalera de resoluciones y amplitudes (cinco niveles hasta dx = 50 m)."""
    log("[rev] escalera del pico: 5 niveles x 5 amplitudes")
    a_ex = _a_exacta()
    out = {"A_exact_linear": a_ex, "levels": list(NIVELES), "by_delta_p": {}}
    for dp in AMPLITUDES:
        filas = [_pico(n, dp) for n in NIVELES]
        a = [f["A_final"] for f in filas]
        out["by_delta_p"][f"{dp:g}"] = {
            "A_final": a, "A_track": [f["A_track"] for f in filas],
            "sigma_over_dx": [f["sigma_over_dx"] for f in filas],
            "rel_err_vs_exact": [(a_ex - v) / a_ex for v in a],
            "eps": abs(inverse_barometer(dp)) / SW["DEPTH"],
            "richardson_3_finest": _richardson(a[-3:]),
            "richardson_4_levels": _richardson(a[:4])}
        log(f"[rev]   dP = {dp:+g} Pa: A(dx=50 m) = {a[-1]:.6f}")
    p100 = out["by_delta_p"]["100"]
    r5 = p100["richardson_3_finest"]
    out["production_bias_dx400_vs_5level"] = \
        (r5["A_inf"] - p100["A_final"][1]) / r5["A_inf"]
    out["production_bias_dx100_vs_5level"] = \
        (r5["A_inf"] - p100["A_final"][3]) / r5["A_inf"]
    for k in ("100", "-100"):
        b = out["by_delta_p"][k]
        b["detuning_vs_exact_5level"] = \
            (a_ex - b["richardson_3_finest"]["A_inf"]) / a_ex
        b["detuning_vs_exact_4level"] = \
            (a_ex - b["richardson_4_levels"]["A_inf"]) / a_ex
    return out


def exp_control_limitador() -> dict:
    """MC frente a minmod en el limite lineal (dP = 0.01 Pa)."""
    log("[rev] control MC frente a minmod")
    a_ex = _a_exacta()
    out = {"A_exact_linear": a_ex, "rows": []}
    for nx in (1500, 3000, 6000):
        mc, mm = _pico(nx, 0.01, "mc"), _pico(nx, 0.01, "minmod")
        out["rows"].append({"nx": nx, "sigma_over_dx": mc["sigma_over_dx"],
                            "A_mc": mc["A_final"], "A_minmod": mm["A_final"],
                            "rel_err_mc": (a_ex - mc["A_final"]) / a_ex,
                            "rel_err_minmod": (a_ex - mm["A_final"]) / a_ex})
    return out


# ---------------------------------------------------------------------------
# 1D: barrido de produccion a dx = 100 m y contraste con la exacta transitoria
# ---------------------------------------------------------------------------
def _velocidades() -> np.ndarray:
    from constants.titan_params import SWEEP_SPEED_RANGE
    c = resonance_speed(SW["DEPTH"])
    return np.unique(np.concatenate([
        np.linspace(SWEEP_SPEED_RANGE[0], SWEEP_SPEED_RANGE[1], 19), [c]]))


def _barrido_punto(u: float, nx: int, muestras: bool = False,
                   campos: bool = False) -> dict:
    """Una corrida del barrido. Bucle de utils.runners.run_to, paso a paso."""
    dom = flat_channel(SW["L"], nx, SW["DEPTH"])
    pres = MovingGaussianPressure(amplitude=SW["DP"], sigma=SW["SIGMA"],
                                  speed=u, x0=SW["X0"])
    s = NativeFVMSolver()
    cfg = SolverConfig(cfl=SW["CFL"], bc=TRANS)
    s.initialize(dom, quiescent_state(dom),
                 ForcingBundle(pressure=pres, coriolis_enabled=False), cfg)
    t_end = SW["D"] / u
    x = dom.x
    interior = (x > SW["MARGEN"]) & (x < SW["L"] - SW["MARGEN"])
    xi = x[interior]
    zib = abs(inverse_barometer(SW["DP"]))
    serie = {k: [] for k in ("t", "xc", "x_global", "x_window")}
    fotos = []

    def muestra():
        st = s.state
        z = np.abs(st.zeta[interior])
        xc = pres.center(st.t)
        w = np.abs(xi - xc) <= 3.0 * SW["SIGMA"]
        serie["t"].append(st.t)
        serie["xc"].append(xc)
        serie["x_global"].append(float(xi[int(np.argmax(z))]))
        serie["x_window"].append(
            float(xi[int(np.argmax(np.where(w, z, -1.0)))]) if np.any(w)
            else float("nan"))
        if campos:
            fotos.append(st.zeta.astype(np.float32) / zib)

    if muestras:
        muestra()
    paso, k = None, 0
    while s.state.t < t_end:
        dt = min(s.compute_stable_dt(), t_end - s.state.t)
        if dt <= 0.0:
            break
        if paso is None:
            paso = max(1, int(round(t_end / dt / 200.0)))
        s.step(dt)
        k += 1
        if muestras and (k % paso == 0 or s.state.t >= t_end):
            muestra()
    z = s.state.zeta[interior]
    out = {"u": u, "A": float(amplification_from_field(z, SW["DP"])),
           "A_bound": float(bound_amplification(
               z, xi, pres.center(s.state.t), SW["DP"], 3.0, SW["SIGMA"]))}
    if muestras:
        out["series"] = {k2: np.asarray(v) for k2, v in serie.items()}
        if campos:
            out["series"]["zeta"] = np.stack(fotos)
            out["series"]["x"] = x
    return out


def exp_barrido_dx100() -> dict:
    """Barrido de produccion (20 U) a dx = 100 m (nx = 6000)."""
    log("[rev] barrido de produccion a dx = 100 m (20 corridas)")
    us = _velocidades()
    filas = [_barrido_punto(float(u), 6000) for u in us]
    a = [f["A"] for f in filas]
    ip = int(np.argmax(a))
    c = resonance_speed(SW["DEPTH"])
    return {"nx": 6000, "speeds": [float(u) for u in us],
            "froude": [float(u / c) for u in us], "amplification": a,
            "bound_amplification": [f["A_bound"] for f in filas],
            "peak_speed": float(us[ip]), "peak_amplification": a[ip]}


def _exacta_barrido(nx: int, u: float) -> tuple[float, float]:
    dx = SW["L"] / nx
    x = (np.arange(nx) + 0.5) * dx
    x = x[(x > SW["MARGEN"]) & (x < SW["L"] - SW["MARGEN"])]
    c = resonance_speed(SW["DEPTH"])
    t = SW["D"] / u
    eta = np.abs(proudman_flat_exact(x, t, u, c, SW["SIGMA"],
                                     shape="gaussian", x0=SW["X0"]))
    w = np.abs(x - (SW["X0"] + u * t)) <= 3.0 * SW["SIGMA"]
    return float(eta.max()), float(eta[w].max())


def exp_ligada_frente_a_exacta(barrido_dx400: dict, barrido_dx100: dict
                               ) -> dict:
    """Respuesta del barrido frente a la solucion transitoria exacta lineal
    (y frente al factor estacionario, que no existe en F = 1)."""
    log("[rev] barrido frente a la solucion transitoria exacta")
    out = {}
    for nombre, nx, b in (("dx400", 1500, barrido_dx400),
                          ("dx100", 6000, barrido_dx100)):
        filas = []
        for u, a_g, a_b in zip(b["speeds"], b["amplification"],
                               b["bound_amplification"]):
            eg, eb = _exacta_barrido(nx, u)
            fr = atmospheric_froude(u, SW["DEPTH"])
            st = (proudman_amplification(fr) if abs(fr - 1.0) > 1e-12
                  else None)
            filas.append({"F": fr, "exact_global": eg, "exact_bound": eb,
                          "dev_global": abs(a_g - eg) / eg,
                          "dev_bound": abs(a_b - eb) / eb,
                          "dev_bound_vs_steady": (abs(a_b - st) / st
                                                  if st else None)})
        i = int(np.argmax([f["dev_bound"] for f in filas]))
        out[nombre] = {"rows": filas, "max_dev_bound": filas[i]["dev_bound"],
                       "F_at_max": filas[i]["F"]}
    out["mesh_bias_bound"] = [
        abs(a4 - a1) / a1 for a4, a1 in
        zip(barrido_dx400["bound_amplification"],
            barrido_dx100["bound_amplification"])]
    return out


def exp_curva_exacta(ligada: dict) -> dict:
    """Solucion transitoria exacta lineal en una malla densa de U, para
    dibujarla como curva: maximo en la ventana de 3 sigma en t = D/U, en los
    mismos centros de celda y con la misma funcion que bound_vs_exact (dx =
    100 m). Analitica. Las 20 velocidades del barrido estan en la malla y ahi
    debe dar bit a bit los valores de bound_vs_exact."""
    log("[rev] curva exacta transitoria en malla densa de U")
    c = resonance_speed(SW["DEPTH"])
    # k/20 es exacto en las velocidades enteras del barrido
    us = np.unique(np.concatenate([np.arange(40, 401) / 20.0, [c]]))
    e = {float(u): _exacta_barrido(6000, float(u))[1] for u in us}
    for u, fila in zip(_velocidades(), ligada["dx100"]["rows"]):
        if e.get(float(u)) != fila["exact_bound"]:
            raise SystemExit(f"ABORTA: la curva exacta no reproduce "
                             f"bound_vs_exact en U = {u!r}")
    return {"nx": 6000, "speeds": list(e), "exact_bound": list(e.values())}


# ---------------------------------------------------------------------------
# MMS: normas completas y mapa del limitador
# ---------------------------------------------------------------------------
_CASOS_MMS = {"1d_none": (False, "none", 2), "2d_none": (True, "none", 2),
              "2d_mc": (True, "mc", 2), "2d_minmod": (True, "minmod", 2),
              "2d_order1": (True, "minmod", 1)}
_N_MMS = (32, 64, 128, 256)


def _extremos(w, eje):
    dm = w - np.roll(w, 1, axis=eje)
    dp = np.roll(w, -1, axis=eje) - w
    return dm * dp <= 0.0


def _recortadas(w, eje):
    dm = w - np.roll(w, 1, axis=eje)
    dp = np.roll(w, -1, axis=eje) - w
    return (dm * dp <= 0.0) & (0.5 * (dm + dp) != 0.0)


def _dist_periodica(mask, idx, n):
    pos = np.argwhere(mask)
    if pos.size == 0:
        return -1
    d = np.abs(pos - np.asarray(idx))
    d = np.minimum(d, np.asarray(n) - d)
    return int(np.min(np.max(d, axis=1)))


def _mms_corrida(caso: str, n: int) -> dict:
    dos_d, limiter, order = _CASOS_MMS[caso]
    L, t_end = 1000.0, 20.0
    dx = L / n
    x = (np.arange(n) + 0.5) * dx
    if dos_d:
        mms = default_mms_2d(L, L)
        X, Y = np.meshgrid(x, x)
        h0 = mms.rest_depth(X, Y)
        dom = Domain(x=x, y=x.copy(), bathymetry=h0, lat0_deg=0.0)
        s = NativeFVMSolver2D(g=mms.g, order=order, limiter=limiter,
                              extra_source=mms.source_2d())
        bc = {k: "periodic" for k in ("west", "east", "south", "north")}
        medida = dx * dx
    else:
        mms = default_mms_1d(L)
        X, Y = x, np.zeros_like(x)
        h0 = mms.rest_depth(X, Y)
        dom = Domain(x=x, y=np.array([0.0]), bathymetry=h0, lat0_deg=0.0)
        s = NativeFVMSolver(g=mms.g, order=order, limiter=limiter,
                            extra_source=mms.source_1d())
        bc = {"west": "periodic", "east": "periodic"}
        medida = dx
    zeta, u, v = mms.exact_primitive(X, Y, 0.0)
    s.initialize(dom, State(zeta.copy(), u.copy(), v.copy()),
                 ForcingBundle(coriolis_enabled=False),
                 SolverConfig(cfl=0.45, bc=bc))
    while s.state.t < t_end:
        dt = min(s.compute_stable_dt(), t_end - s.state.t)
        if dt <= 0.0:
            break
        s.step(dt)
    st = s.state
    h_num = st.zeta + h0
    h_ex, u_ex, v_ex = mms.exact(X, Y, st.t)
    num = {"h": h_num, "hu": h_num * st.u, "hv": h_num * st.v}
    ex = {"h": h_ex, "hu": h_ex * u_ex, "hv": h_ex * v_ex}
    out = {}
    for k in ("h", "hu", "hv"):
        e = num[k] - ex[k]
        out[f"L1_{k}"] = float(np.sum(np.abs(e)) * medida)
        out[f"L2_{k}"] = float(np.sqrt(np.sum(e * e) * medida))
        out[f"Linf_{k}"] = float(np.max(np.abs(e)))
    ejes = (0, 1) if dos_d else (0,)
    eta_ex = h_ex + mms.bed_elevation(X, Y)
    ext = np.zeros(np.shape(h_ex), dtype=bool)
    for w in ((eta_ex, u_ex, v_ex) if dos_d else (eta_ex, u_ex)):
        for eje in ejes:
            ext |= _extremos(np.asarray(w, dtype=float), eje)
    err_h = np.abs(num["h"] - ex["h"])
    imax = np.unravel_index(int(np.argmax(err_h)), err_h.shape)
    out["dist_err_max_to_extremum_cells"] = _dist_periodica(ext, imax,
                                                            err_h.shape)
    rec = np.zeros(np.shape(h_ex), dtype=bool)
    for w in (st.zeta, st.u, st.v, -h0):
        for eje in ejes:
            rec |= _recortadas(np.asarray(w, dtype=float), eje)
    out["clipped_fraction"] = float(np.mean(rec))
    return out


def exp_normas_mms() -> dict:
    """Normas L1, L2 y Linf de h, hu y hv para las cinco configuraciones."""
    log("[rev] normas MMS (5 configuraciones x 4 mallas)")
    out = {"resolutions": list(_N_MMS)}
    for caso in _CASOS_MMS:
        filas = [_mms_corrida(caso, n) for n in _N_MMS]
        bloque = {k: [f[k] for f in filas] for k in filas[0]}
        for k in list(bloque):
            if k.startswith(("L1_", "L2_", "Linf_")) and min(bloque[k]) > 0:
                bloque[f"order_{k}"] = float(-np.polyfit(
                    np.log(_N_MMS), np.log(bloque[k]), 1)[0])
        out[caso] = bloque
    return out


# ---------------------------------------------------------------------------
# 1D: sensibilidad a la CFL y a la duracion; Hovmoller; gemelo 1D del canal 2D
# ---------------------------------------------------------------------------
def _canal_f1(nx: int, cfl: float, d: float) -> dict:
    L = d + 2.0e5
    c = resonance_speed(SW["DEPTH"])
    dom = flat_channel(L, nx, SW["DEPTH"])
    pres = MovingShapedPressure(amplitude=SW["DP"], length=SW["SIGMA"],
                                speed=c, shape="gaussian", x0=SW["X0"])
    interior = (dom.x > SW["MARGEN"]) & (dom.x < L - SW["MARGEN"])
    r = run_tracked(dom, quiescent_state(dom),
                    ForcingBundle(pressure=pres, coriolis_enabled=False),
                    SolverConfig(cfl=cfl, bc=TRANS), t_end=d / c,
                    length=SW["SIGMA"], window_lengths=3.0,
                    interior=interior, order=2)
    zib = abs(inverse_barometer(SW["DP"]))
    return {"nx": nx, "cfl": cfl, "D_m": d, "n_steps": r.n_steps,
            "A_track": r.bound_max / zib,
            "A_final": float(np.max(np.abs(r.zeta_final[interior])) / zib),
            "E_final": float(r.diagnostics["energy"]),
            "A_exact_linear": float(proudman_flat_exact_amplification(
                1.0, d / SW["SIGMA"], shape="gaussian"))}


def exp_sensibilidad_cfl_1d() -> dict:
    log("[rev] sensibilidad 1D a la CFL y a la duracion")
    filas = [_canal_f1(1500, c, 4.0e5) for c in (0.45, 0.30, 0.20)]
    filas.append(_canal_f1(3000, 0.45, 4.0e5))
    filas += [_canal_f1(int(round((d + 2.0e5) / 400.0)), 0.45, d)
              for d in (2.0e5, 8.0e5)]
    a45, a20, a3k = filas[0], filas[2], filas[3]
    crit = {}
    for q in ("E_final", "A_track"):
        crit[q] = {"V_cfl": abs(a45[q] - a20[q]) / abs(a20[q]),
                   "S_mesh": abs(a45[q] - a3k[q]) / abs(a3k[q])}
    return {"runs": filas, "cfl_vs_mesh": crit}


def exp_hovmoller_1d(outdir: Path) -> dict:
    """Hovmoller del canal de produccion (dx = 400 m) para F = 0.68, 1, 1.36:
    posicion del centro, del maximo global y del maximo en +-3 sigma."""
    log("[rev] Hovmoller 1D")
    c = resonance_speed(SW["DEPTH"])
    out, series = {}, {}
    for u in (10.0, c, 20.0):
        r = _barrido_punto(float(u), 1500, muestras=True, campos=True)
        s = r["series"]
        clave = f"F{u / c:.2f}"
        series[clave] = (u, s)
        out[clave] = {"u": float(u), "A": r["A"],
                      "final_offset_window_sigma":
                      float((s["x_window"][-1] - s["xc"][-1]) / SW["SIGMA"]),
                      "final_offset_global_sigma":
                      float((s["x_global"][-1] - s["xc"][-1]) / SW["SIGMA"])}
        for nombre, F in (("exact_global_offset_sigma", u / c),):
            xx = np.linspace(3.0e5, 6.0e5, 300001)
            t = SW["D"] / u
            e = proudman_flat_exact(xx, t, u, c, SW["SIGMA"],
                                    shape="gaussian", x0=SW["X0"])
            out[clave][nombre] = float(
                (xx[int(np.argmax(np.abs(e)))] - (SW["X0"] + u * t))
                / SW["SIGMA"])
    _dibuja(mf.figura_hovmoller_1d, outdir,
            {u / c: (u, s) for u, s in series.values()}, SW["SIGMA"])
    return out


def exp_gemelo_1d() -> dict:
    """Canal 1D cerrado con la gaussiana de sigma = 20 km: la referencia 1D de
    la demostracion 2D (mismo h, U = c, dP y recorrido)."""
    log("[rev] gemelo 1D de la demostracion 2D")
    out = {}
    for nx in (600, 2400):
        c = resonance_speed(SW["DEPTH"])
        dom = flat_channel(6.0e5, nx, SW["DEPTH"])
        pres = MovingShapedPressure(amplitude=SW["DP"], length=2.0e4,
                                    speed=c, shape="gaussian", x0=1.0e5)
        t_end = 4.0e5 / c
        r = run_tracked(dom, quiescent_state(dom),
                        ForcingBundle(pressure=pres, coriolis_enabled=False),
                        SolverConfig(cfl=0.45, bc=REFL1), t_end=t_end,
                        length=2.0e4, window_lengths=3.0,
                        snapshot_times=tuple(t_end * k / 6.0
                                             for k in range(1, 7)),
                        order=2)
        zib = abs(inverse_barometer(SW["DP"]))
        out[f"nx{nx}"] = {"dx_m": 6.0e5 / nx, "n_steps": r.n_steps,
                          "A_track": r.bound_max / zib,
                          "A_final": float(np.max(np.abs(r.zeta_final)) / zib),
                          "mass_rel_error":
                          float(r.diagnostics["mass_rel_error"])}
    out["A_exact_linear_D_over_sigma_20"] = float(
        proudman_flat_exact_amplification(1.0, 20.0, shape="gaussian"))
    return out


# ---------------------------------------------------------------------------
# Balance de energia del gemelo 1D: el mismo balance que el canal 2D cerrado
# (E(t) - E(0) = W_P(t) - D_num(t)), sobre el gemelo de exp_gemelo_1d.
# ---------------------------------------------------------------------------
GEMELO = dict(DEPTH=160.0, DP=100.0, SIGMA=2.0e4, X0=1.0e5)
# (corrida, dx [m], CFL, D [m], L [m]): las siete del balance 1D
CORRIDAS_E1D = (("E1", 1.0e3, 0.45, 4.0e5, 6.0e5),
                ("E2", 2.5e2, 0.45, 4.0e5, 6.0e5),
                ("E3", 2.0e3, 0.45, 4.0e5, 6.0e5),
                ("E4", 2.0e3, 0.30, 4.0e5, 6.0e5),
                ("E5", 2.0e3, 0.20, 4.0e5, 6.0e5),
                ("E6", 2.0e3, 0.45, 2.0e5, 6.0e5),
                ("E7", 2.0e3, 0.45, 8.0e5, 1.0e6))


def _gradiente_presion_1d(s: NativeFVMSolver, pres, t: float) -> np.ndarray:
    """dP/dx en los centros de celda, como lo calcula el solver: P evaluada
    en las celdas extendidas (con las fantasma) y diferencia centrada."""
    p = np.asarray(pres.evaluate(s._x_ext, s._y_ext, t), dtype=float)
    return (p[NG + 1:NG + s.nx + 1] - p[NG - 1:NG + s.nx - 1]) / (2.0 * s.dx)


def _monta_gemelo_1d(dx: float, cfl: float, L: float, dp: float,
                     presion=None, estado0=None):
    """Solver, presion y dominio del gemelo 1D (identicos a exp_gemelo_1d y a
    run_tracked: NativeFVMSolver(g=None, order=2, limiter='minmod'))."""
    nx = int(round(L / dx))
    c = resonance_speed(GEMELO["DEPTH"])
    dom = flat_channel(L, nx, GEMELO["DEPTH"])
    pres = presion if presion is not None else MovingShapedPressure(
        amplitude=dp, length=GEMELO["SIGMA"], speed=c, shape="gaussian",
        x0=GEMELO["X0"])
    config = SolverConfig(cfl=cfl, bc=REFL1)
    s = NativeFVMSolver(g=None, order=2, limiter="minmod")
    s.initialize(dom, quiescent_state(dom) if estado0 is None else estado0,
                 ForcingBundle(pressure=pres, coriolis_enabled=False), config)
    return s, pres, dom, config, c


def balance_gemelo_1d(dx: float, cfl: float, D: float, L: float,
                      dp: float = GEMELO["DP"], presion=None,
                      estado0=None) -> dict:
    """
    Gemelo 1D cerrado con el balance de energia del canal 2D:
    E(t) = diagnostics()["energy"], W_P = trapecio en cada paso de
    P(t) = -sum(h u (1/rho) dP/dx) dx con el dP/dx del solver, y
    B = W_P - [E - E(0)] = D_num. Bucle temporal = el de run_tracked para el
    gemelo (incluidos sus seis recortes de dt en t_final*k/6); A_track con su
    ventana de 3 sigma, evaluada en cada paso. El muestreo del balance (~400
    instantes por numero de paso) no recorta dt. Solo lee el estado publico.
    presion/estado0 solo existen para la prueba de humo de W_P.
    """
    s, pres, dom, config, c = _monta_gemelo_1d(dx, cfl, L, dp, presion,
                                               estado0)
    t_end = D / c
    rho = DEFAULT_FLUID.rho
    h0 = np.asarray(s.h0, dtype=float)
    x = np.asarray(dom.x, dtype=float)
    semi = 3.0 * GEMELO["SIGMA"]
    zib = abs(inverse_barometer(GEMELO["DP"]))
    # Los seis instantes del gemelo, con la misma expresion y el mismo filtro
    # que run_tracked: forman parte de su secuencia de pasos.
    pendientes = sorted(float(t_) for t_ in
                        tuple(t_end * k / 6.0 for k in range(1, 7))
                        if t_ <= t_end)

    def potencia(st) -> float:
        dpdx = _gradiente_presion_1d(s, pres, st.t)
        h = st.zeta + h0
        return -float(np.sum(h / rho * (st.u * dpdx)) * s.dx)

    def ventana(st) -> float:
        az = np.abs(st.zeta)
        xc = pres.center(st.t)
        i0 = int(np.searchsorted(x, xc - semi, side="left"))
        i1 = int(np.searchsorted(x, xc + semi, side="right"))
        return float(az[i0:i1].max()) if i1 > i0 else -1.0

    st = s.state
    d0 = s.diagnostics()
    e0, m0 = d0["energy"], d0["mass"]
    pp = potencia(st)
    wp = 0.0
    ser = {k: [] for k in ("t", "E", "M", "W_P", "B")}

    def registra(st_, d_):
        ser["t"].append(st_.t)
        ser["E"].append(d_["energy"])
        ser["M"].append(d_["mass"])
        ser["W_P"].append(wp)
        ser["B"].append(wp - (d_["energy"] - e0))

    registra(st, d0)
    mejor, mejor_t = ventana(st), st.t
    k, muestreo = 0, None
    while s.state.t < t_end:
        t = s.state.t
        dt = s.compute_stable_dt()
        if config.max_dt is not None:
            dt = min(dt, config.max_dt)
        dt = min(dt, t_end - t)
        if pendientes and t + dt >= pendientes[0]:
            dt = pendientes[0] - t
        if dt <= 0.0:
            if pendientes and t >= pendientes[0]:
                pendientes.pop(0)
                continue
            break
        if muestreo is None:
            muestreo = max(1, int(round(t_end / dt / 400.0)))
        s.step(dt)
        k += 1
        st = s.state
        pp1 = potencia(st)
        wp += 0.5 * dt * (pp + pp1)
        pp = pp1
        a = ventana(st)
        if a > mejor:
            mejor, mejor_t = a, st.t
        if pendientes and abs(st.t - pendientes[0]) <= 1e-9 * \
                max(1.0, pendientes[0]):
            pendientes.pop(0)
        if k % muestreo == 0 or st.t >= t_end:
            registra(st, s.diagnostics())
    d = s.diagnostics()
    if ser["t"][-1] != s.state.t:
        registra(s.state, d)
    M = np.asarray(ser["M"])
    B = np.asarray(ser["B"])
    zf = s.state.zeta
    return {"dx_m": float(dx), "cfl": float(cfl), "D_m": float(D),
            "L_m": float(L), "nx": int(s.nx), "n_steps": int(d["n_steps"]),
            "t_final_s": float(s.state.t), "n_samples": int(B.size),
            "A_track": mejor / zib, "A_track_time_s": float(mejor_t),
            "A_final": float(np.max(np.abs(zf)) / zib),
            "E0": float(e0), "E_final": float(d["energy"]),
            "W_P_final": float(wp), "D_num_final": float(B[-1]),
            "D_num_over_W_P": float(B[-1] / wp) if wp != 0.0 else 0.0,
            "B_min": float(B.min()),
            "B_min_over_W_P_final": float(B.min() / wp) if wp != 0.0 else 0.0,
            "mass_drift_max": float(np.max(np.abs(M - m0)) / m0),
            "is_finite": bool(d["is_finite"]),
            "_series": {k2: np.asarray(v) for k2, v in ser.items()}}


def comprueba_gradiente_1d(dx: float = 1.0e3, cfl: float = 0.45,
                           L: float = 6.0e5) -> dict:
    """El dP/dx reproducido es el del solver, bit a bit: en una instancia
    APARTE (la de produccion no se toca), tras un paso, el operador del solver
    con presion debe ser el operador sin presion menos h*dP/dx/rho calculado
    aqui, en el mismo orden de operaciones que el solver."""
    s, pres, dom, config, _ = _monta_gemelo_1d(dx, cfl, L, GEMELO["DP"])
    s.step(s.compute_stable_dt())
    b = NativeFVMSolver(g=None, order=2, limiter="minmod")
    b.initialize(dom, quiescent_state(dom),
                 ForcingBundle(pressure=None, coriolis_enabled=False), config)
    h, hu, hv, t = s._h.copy(), s._hu.copy(), s._hv.copy(), s.state.t
    con = [np.array(a, copy=True) for a in s._rhs(h, hu, hv, t)]
    sin = [np.array(a, copy=True) for a in b._rhs(h, hu, hv, t)]
    dpdx = _gradiente_presion_1d(s, pres, t)
    esperado_hu = sin[1] - h * dpdx / s.fluid.rho
    out = {"rhs_h_identico": bool(np.array_equal(con[0], sin[0])),
           "rhs_hu_identico": bool(np.array_equal(con[1], esperado_hu)),
           "rhs_hv_identico": bool(np.array_equal(con[2], sin[2])),
           "dpdx_no_nulo": bool(np.any(dpdx != 0.0)),
           "u_no_nula": bool(np.any(s.state.u != 0.0))}
    out["pasa"] = all(out.values())
    return out


def exp_balance_1d() -> dict:
    """Balance de energia del gemelo 1D: siete corridas (dx, CFL, duracion),
    tau del balance (CFL 0.45 frente a 0.20 a dx = 2 km, como en 2D) y
    variacion de CFL frente a sesgo de malla."""
    log("[rev] balance de energia del gemelo 1D (7 corridas)")
    corr = {r: balance_gemelo_1d(dx, cfl, d, L)
            for r, dx, cfl, d, L in CORRIDAS_E1D}
    a, b = corr["E3"]["_series"], corr["E5"]["_series"]
    tau = float(np.max(np.abs(a["B"] - np.interp(a["t"], b["t"], b["B"]))))
    return {"runs": {k: _sin_privados(v) for k, v in corr.items()},
            "tau_balance": tau,
            "B_min_ge_minus_tau": {r: bool(corr[r]["B_min"] >= -tau)
                                   for r in ("E1", "E2", "E3")},
            "cfl_vs_mesh": {
                q: {"V_cfl": abs(corr["E3"][q] - corr["E5"][q])
                    / abs(corr["E5"][q]),
                    "S_mesh": abs(corr["E3"][q] - corr["E1"][q])
                    / abs(corr["E1"][q])}
                for q in ("E_final", "A_track")},
            "pressure_gradient_check": comprueba_gradiente_1d()}


def exp_densidad() -> dict:
    """Sensibilidad a la densidad del liquido (canal de produccion, F = 1,
    dx = 100 m): solo cambia rho del fluido."""
    log("[rev] sensibilidad a la densidad del liquido")
    c = resonance_speed(SW["DEPTH"])
    out = {"rows": []}
    for rho in DENSITY_SENSITIVITY_RANGE:
        fl = dataclasses.replace(DEFAULT_FLUID, rho=rho,
                                 name=f"{DEFAULT_FLUID.name}, rho = {rho:g}")
        dom = flat_channel(SW["L"], 6000, SW["DEPTH"])
        pres = MovingGaussianPressure(amplitude=SW["DP"], sigma=SW["SIGMA"],
                                      speed=c, x0=SW["X0"])
        res = run_to(dom, quiescent_state(dom),
                     ForcingBundle(pressure=pres, coriolis_enabled=False),
                     SolverConfig(cfl=SW["CFL"], bc=TRANS),
                     t_end=SW["D"] / c, fluid=fl, sample_every=10 ** 9)
        interior = (dom.x > SW["MARGEN"]) & (dom.x < SW["L"] - SW["MARGEN"])
        z = res.state.zeta[interior]
        zib = abs(inverse_barometer(SW["DP"], fluid=fl))
        a = float(amplification_from_field(z, SW["DP"], fluid=fl))
        out["rows"].append({"rho": rho, "zeta_ib_m": zib,
                            "eps": zib / SW["DEPTH"], "A": a,
                            "zeta_max_m": a * zib})
    a = {r["rho"]: r["A"] for r in out["rows"]}
    out["rel_A_650_vs_450"] = abs(a[650.0] - a[450.0]) / a[450.0]
    return out


# ---------------------------------------------------------------------------
# 2D: verificaciones nuevas
# ---------------------------------------------------------------------------
def exp_rotacion_90() -> dict:
    """El problema de la consistencia 2D-1D girado 90 grados (dt fijo)."""
    log("[rev] rotacion de 90 grados")
    L, nx, ny, depth, dp, sig, x0, dt = 3.0e5, 750, 8, 160.0, 100.0, \
        1.0e4, 3.0e4, 6.0
    c = resonance_speed(depth)
    u = 0.95 * c
    t_end = 1.0e5 / u
    dx = L / nx
    dom_x = transverse_invariant_channel(L, ny * dx, nx, ny,
                                         np.full(nx, depth))
    sx = NativeFVMSolver2D()
    sx.initialize(dom_x, quiescent_state_2d(dom_x),
                  ForcingBundle(pressure=MovingPressureFront2D(
                      amplitude=dp, sigma=sig, speed=u, heading_deg=0.0,
                      x0=x0, y0=0.0), coriolis_enabled=False),
                  SolverConfig(cfl=0.45, bc={"west": "transmissive",
                                             "east": "transmissive",
                                             "south": "reflective",
                                             "north": "reflective"}))
    xs = (np.arange(ny) + 0.5) * dx
    ys = (np.arange(nx) + 0.5) * dx
    dom_y = Domain(x=xs, y=ys, bathymetry=np.full((nx, ny), depth),
                   lat0_deg=78.0)
    sy = NativeFVMSolver2D()
    sy.initialize(dom_y, quiescent_state_2d(dom_y),
                  ForcingBundle(pressure=MovingPressureFront2D(
                      amplitude=dp, sigma=sig, speed=u, heading_deg=90.0,
                      x0=0.0, y0=x0), coriolis_enabled=False),
                  SolverConfig(cfl=0.45, bc={"west": "reflective",
                                             "east": "reflective",
                                             "south": "transmissive",
                                             "north": "transmissive"}))
    for s in (sx, sy):
        while s.state.t < t_end:
            paso = min(dt, t_end - s.state.t)
            if paso <= 0.0:
                break
            s.step(paso)
    zx, zy = sx.state.zeta[0, :], sy.state.zeta[:, 0]
    return {"rel_error_rotated": float(np.max(np.abs(zy - zx))
                                       / np.max(np.abs(zx))),
            "u_max_rotated": float(np.max(np.abs(sy.state.u)))}


def exp_conservacion_2d() -> dict:
    """Conservacion en cuenca cerrada 2D (montaje de la compuerta 2D)."""
    log("[rev] conservacion 2D")
    LX, LY, depth = 2.0e4, 1.5e4, 160.0
    dom = bumpy_basin(LX, LY, 100, 75, depth, bump_height=100.0,
                      bump_center=(0.65 * LX, 0.4 * LY), bump_width=0.07 * LX)
    init = gaussian_surface_state_2d(dom, 2.0, 0.06 * LX,
                                     center=(0.3 * LX, 0.6 * LY))
    s = NativeFVMSolver2D(order=2)
    s.initialize(dom, init, ForcingBundle(coriolis_enabled=False),
                 SolverConfig(cfl=0.45, bc=CERRADA))
    t_end = 3.0 * LX / np.sqrt(TITAN.g * depth)
    mon = ConservationMonitor()
    mon.sample(s)
    n = 0
    while s.state.t < t_end:
        dt = min(s.compute_stable_dt(), t_end - s.state.t)
        if dt <= 0.0:
            break
        s.step(dt)
        n += 1
        if n % 20 == 0:
            mon.sample(s)
    mon.sample(s)
    return {"mass_drift_2d": mon.mass_drift,
            "energy_growth_2d": mon.energy_growth}


def exp_barometro_inverso_2d() -> dict:
    """Barometro inverso estatico 2D con la perturbacion gaussiana isotropa."""
    log("[rev] barometro inverso estatico 2D")
    L, n, depth, dp = 2.0e5, 200, 160.0, 100.0
    dx = L / n
    x = (np.arange(n) + 0.5) * dx
    dom = Domain(x=x, y=x.copy(), bathymetry=np.full((n, n), depth),
                 lat0_deg=78.0)
    t_c = L / np.sqrt(TITAN.g * depth)
    ic = n // 2
    pres = MovingGaussianPressure2D(amplitude=dp, sigma=2.0e4, speed=0.0,
                                    heading_deg=0.0, x0=float(x[ic]),
                                    y0=float(x[ic]), t_ramp=5.0 * t_c)
    s = NativeFVMSolver2D(order=2, limiter="minmod")
    z0 = np.zeros((n, n))
    s.initialize(dom, State(z0.copy(), z0.copy(), z0.copy()),
                 ForcingBundle(pressure=pres,
                               friction=LinearFriction(r=2.0e-4),
                               coriolis_enabled=False),
                 SolverConfig(cfl=0.45, bc=CERRADA))
    t_end = 12.0 * t_c
    m0 = s.diagnostics()["mass"]
    deriva, k = 0.0, 0
    while s.state.t < t_end:
        dt = min(s.compute_stable_dt(), t_end - s.state.t)
        if dt <= 0.0:
            break
        s.step(dt)
        k += 1
        if k % 200 == 0:
            deriva = max(deriva, abs(s.diagnostics()["mass"] - m0) / m0)
    deriva = max(deriva, abs(s.diagnostics()["mass"] - m0) / m0)
    st = s.state
    X, Y = np.meshgrid(x, x)
    lejos = np.hypot(X - x[ic], Y - x[ic]) >= 9.0e4
    p = pres.evaluate(X, Y, st.t)
    dz = float(st.zeta[ic, ic] - st.zeta[lejos].mean())
    dpe = float(p[ic, ic] - p[lejos].mean())
    teo = float(inverse_barometer(dpe))
    return {"zeta_numeric": dz, "zeta_theory": teo,
            "rel_error": abs(dz - teo) / abs(teo), "mass_drift": deriva}


def _canal_2d(W: float, dx: float, cfl: float, D: float, n_man=None,
              energia_cada_muestra: bool = False) -> dict:
    """Canal CERRADO de 600 km (D + 200 km) con la gaussiana isotropa a F = 1:
    balance de energia, masa, A_track (ventana circular de 3 sigma), linea
    central e instantaneas. Solo lee el estado publico del solver.
    energia_cada_muestra: evaluar la potencia del forzamiento solo en los
    instantes muestreados (lectura pura: no altera la integracion)."""
    depth, dp, sig, x0 = 160.0, 100.0, 2.0e4, 1.0e5
    L = D + 2.0e5
    nx, ny = int(round(L / dx)), int(round(W / dx))
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    h0 = np.full((ny, nx), depth)
    dom = Domain(x=x, y=y, bathymetry=h0, lat0_deg=78.0)
    U = float(np.sqrt(TITAN.g * depth))
    pres = MovingGaussianPressure2D(amplitude=dp, sigma=sig, speed=U,
                                    heading_deg=0.0, x0=x0, y0=0.5 * W)
    fr = ManningFriction(n=float(n_man), g=TITAN.g) if n_man else None
    s = NativeFVMSolver2D(order=2, limiter="minmod")
    z0 = np.zeros((ny, nx))
    s.initialize(dom, State(z0.copy(), z0.copy(), z0.copy()),
                 ForcingBundle(pressure=pres, friction=fr,
                               coriolis_enabled=False),
                 SolverConfig(cfl=cfl, bc=CERRADA))
    rho, da = DEFAULT_FLUID.rho, dx * dx
    xe = x[0] + (np.arange(nx + 4) - 2) * dx
    ye = y[0] + (np.arange(ny + 4) - 2) * dx
    Xe, Ye = np.meshgrid(xe, ye)
    X, Y = np.meshgrid(x, y)
    zib = abs(inverse_barometer(dp))
    semi = 3.0 * sig

    def potencias(st):
        pe = pres.evaluate(Xe, Ye, st.t)
        dpdx = (pe[2:-2, 3:-1] - pe[2:-2, 1:-3]) / (2.0 * dx)
        dpdy = (pe[3:-1, 2:-2] - pe[1:-3, 2:-2]) / (2.0 * dx)
        h = st.zeta + h0
        pp = -float(np.sum(h / rho * (st.u * dpdx + st.v * dpdy)) * da)
        pf = 0.0
        if fr is not None:
            ax, ay = fr.stress(st, h)
            pf = float(np.sum(h * (st.u * ax + st.v * ay)) * da)
        return pp, pf

    def ventana(st):
        xc, yc = pres.center(st.t)
        i0, i1 = np.searchsorted(x, [xc - semi, xc + semi])
        j0, j1 = np.searchsorted(y, [yc - semi, yc + semi])
        sub = np.abs(st.zeta[j0:j1, i0:i1])
        if sub.size == 0:
            return float("nan")
        r2 = (X[j0:j1, i0:i1] - xc) ** 2 + (Y[j0:j1, i0:i1] - yc) ** 2
        return float(np.where(r2 <= semi * semi, sub, -1.0).max())

    t_end = D / U
    fotos_t = [t_end * k / 6.0 for k in range(1, 7)]
    jm = ny // 2
    st = s.state
    d0 = s.diagnostics()
    e0, m0 = d0["energy"], d0["mass"]
    pp, pf = potencias(st)
    t_pp = st.t
    wp = wf = 0.0
    ser = {k: [] for k in ("t", "E", "M", "W_P", "W_f", "B")}
    linea_t, linea, fotos = [], [], {}
    mejor, k, muestreo = 0.0, 0, None

    def registra(st_, d_):
        ser["t"].append(st_.t)
        ser["E"].append(d_["energy"])
        ser["M"].append(d_["mass"])
        ser["W_P"].append(wp)
        ser["W_f"].append(wf)
        ser["B"].append(wp + wf - (d_["energy"] - e0))
        linea_t.append(st_.t)
        linea.append((0.5 * (st_.zeta[jm - 1, :] + st_.zeta[jm, :]))
                     .astype(np.float32))

    registra(st, d0)
    while s.state.t < t_end:
        t = s.state.t
        dt = min(s.compute_stable_dt(), t_end - t)
        if fotos_t and t + dt >= fotos_t[0]:
            dt = fotos_t[0] - t
        if dt <= 0.0:
            break
        if muestreo is None:
            muestreo = max(1, int(round(t_end / dt / 400.0)))
        s.step(dt)
        k += 1
        st = s.state
        toca = k % muestreo == 0 or st.t >= t_end
        if not energia_cada_muestra:
            # Trapecio en cada paso.
            pp1, pf1 = potencias(st)
            wp += 0.5 * dt * (pp + pp1)
            wf += 0.5 * dt * (pf + pf1)
            pp, pf = pp1, pf1
        elif toca:
            # Trapecio entre instantes muestreados (lectura pura del estado).
            pp1, pf1 = potencias(st)
            wp += 0.5 * (st.t - t_pp) * (pp + pp1)
            wf += 0.5 * (st.t - t_pp) * (pf + pf1)
            pp, pf, t_pp = pp1, pf1, st.t
        mejor = max(mejor, ventana(st))
        if fotos_t and abs(st.t - fotos_t[0]) <= 1e-9 * max(1.0, fotos_t[0]):
            fotos[fotos_t.pop(0)] = st.zeta.astype(np.float32)
        if toca:
            registra(st, s.diagnostics())
    d = s.diagnostics()
    M = np.asarray(ser["M"])
    zf = s.state.zeta
    return {"W_m": W, "dx_m": dx, "cfl": cfl, "D_m": D, "nx": nx, "ny": ny,
            "manning_n": n_man, "n_steps": k,
            "A_track": mejor / zib,
            "A_final": float(np.max(np.abs(zf)) / zib),
            "E_final": float(d["energy"]), "W_P_final": wp,
            "D_f_final": -wf, "D_num_final": float(ser["B"][-1]),
            "D_num_min": float(np.min(ser["B"])),
            "D_f_min": float(-np.max(ser["W_f"])),
            "mass_drift_max": float(np.max(np.abs(M - m0)) / m0),
            "symmetry_rel": float(np.max(np.abs(zf - zf[::-1, :]))
                                  / max(np.max(np.abs(zf)), 1e-300)),
            "_series": {k2: np.asarray(v) for k2, v in ser.items()},
            "_line": (np.asarray(linea_t), np.stack(linea)),
            "_snaps": {t_: fotos[t_] for t_ in sorted(fotos)},
            "_xy": (x, y), "_x0": x0, "_U": U}


def _sin_privados(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def exp_sensibilidad_cfl_2d() -> tuple[dict, list]:
    """Canal cerrado a dx = 2 km con tres CFL y tres duraciones."""
    log("[rev] sensibilidad 2D a la CFL y a la duracion (5 corridas)")
    corr = {}
    for cfl in (0.45, 0.30, 0.20):
        corr[f"cfl{cfl:.2f}_D400"] = _canal_2d(2.0e5, 2.0e3, cfl, 4.0e5)
    for d in (2.0e5, 8.0e5):
        corr[f"cfl0.45_D{int(d / 1e3)}"] = _canal_2d(2.0e5, 2.0e3, 0.45, d)
    a, b = corr["cfl0.45_D400"]["_series"], corr["cfl0.20_D400"]["_series"]
    tau = float(np.max(np.abs(a["B"] - np.interp(a["t"], b["t"], b["B"]))))
    return {"runs": {k: _sin_privados(v) for k, v in corr.items()},
            "tau_balance": tau}, corr


_W200: dict = {}


def _canal_w200() -> dict:
    """El canal 2D de W = 200 km, calculado UNA sola vez por proceso. Aislado
    de exp_canal_2d para que una reanudacion que solo necesita sus campos y su
    serie (figuras 4 y 5) no tenga que rehacer el de 400 km."""
    if not _W200:
        log("[rev] canal 2D cerrado, W = 200 km")
        _W200.update(_canal_2d(2.0e5, 1.0e3, 0.45, 4.0e5))
    return _W200


def exp_canal_2d(cfl2d: dict, gemelo: dict) -> dict:
    """Demostracion 2D: canal cerrado de 600 x 200 km y de 600 x 400 km."""
    w200 = _canal_w200()
    log("[rev] canal 2D cerrado, W = 400 km (la mas larga)")
    w400 = _canal_2d(4.0e5, 1.0e3, 0.45, 4.0e5, energia_cada_muestra=True)
    tau = cfl2d["tau_balance"]
    out = {"W200": _sin_privados(w200), "W400": _sin_privados(w400),
           "tau_balance": tau,
           "balance_check_W200": {
               "mass_drift_lt_1e-12": bool(w200["mass_drift_max"] < 1e-12),
               "D_num_min_ge_minus_tau": bool(w200["D_num_min"] >= -tau)},
           "lateral_loss": {
               "ratio_2d_W200_over_1d": w200["A_track"]
               / gemelo["nx600"]["A_track"],
               "ratio_2d_W400_over_1d": w400["A_track"]
               / gemelo["nx600"]["A_track"]}}
    c4 = cfl2d["runs"]
    out["cfl_vs_mesh"] = {
        q: {"V_cfl": abs(c4["cfl0.45_D400"][q] - c4["cfl0.20_D400"][q])
            / abs(c4["cfl0.20_D400"][q]),
            "S_mesh": abs(c4["cfl0.45_D400"][q] - w200[q]) / abs(w200[q])}
        for q in ("E_final", "A_track")}
    return out


def _identico(nuevo: dict, guardado: dict, nombre: str) -> None:
    """Lo recalculado para dibujar debe ser, bit a bit, lo publicado en
    numbers.json; si no, la figura no corresponderia a las cifras."""
    if _sin_privados(nuevo) != guardado:
        raise SystemExit(f"ABORTA: {nombre} recalculado no coincide con "
                         "numbers.json")


def guarda_series(outdir: Path, numeros: dict) -> None:
    """Series temporales de la figura 4 (canal cerrado 1D y 2D, dx = 1 km) en
    energy_budget_series.json, para poder comprobarla sin repetir el 2D."""
    w200 = _canal_w200()
    _identico(w200, numeros["channel_2d"]["W200"], "el canal 2D de 200 km")
    uno = balance_gemelo_1d(*CORRIDAS_E1D[0][1:])
    _identico(uno, numeros["energy_budget_1d"]["runs"]["E1"], "el canal 1D")

    def serie(r: dict, unidades: str, mathtext: str) -> dict:
        s = r["_series"]
        return {"t": s["t"].tolist(), "E": s["E"].tolist(),
                "W_P": s["W_P"].tolist(), "D_num": s["B"].tolist(),
                "units": unidades, "units_mathtext": mathtext}
    (outdir / mf.SERIES).write_text(json.dumps({
        "description": "Energy budget of the closed channel at F = 1, "
                       "dx = 1 km: t [s], energy E, work of the pressure "
                       "forcing W_P and D_num = W_P - (E - E(0)), all per "
                       "unit density.",
        "to_verify": audit_provenance(),
        "channel_1d": serie(uno, "m^4 s^-2", r"m$^4$ s$^{-2}$"),
        "channel_2d_W200": serie(w200, "m^5 s^-2", r"m$^5$ s$^{-2}$")},
        indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    log(f"[series] {mf.SERIES}")


def figuras_del_canal(outdir: Path, numeros: dict) -> None:
    """Todo lo que se dibuja con el canal 2D de 200 km. En una reanudacion
    solo lo recalcula si falta alguna salida; nunca toca el de 400 km."""
    salidas = [mf.SERIES, f"{mf.FIG_CANAL}.png", "fig6_energy_mass_2d.png",
               "fig7_snapshots_2d.png", "fig8_hovmoller_2d.png"]
    if all((outdir / f).is_file() for f in salidas):
        log("[rev] figuras del canal 2D: ya estan (reanudacion)")
    else:
        guarda_series(outdir, numeros)
        w200 = _canal_w200()
        _figuras_canal(outdir, w200)
        _dibuja(mf.figura_canal, outdir, *_campos_canal(w200))
    _dibuja(mf.figura_energia, outdir, json.loads(
        (outdir / mf.SERIES).read_text(encoding="utf-8")), numeros)


def _campos_canal(r: dict) -> tuple:
    zib = abs(inverse_barometer(100.0))
    x, y = r["_xy"]
    t, linea = r["_line"]
    return (x, y, {k: z / zib for k, z in r["_snaps"].items()}, t,
            linea / zib, r["_x0"], r["_U"])


def _dibuja(func, *args, **kw) -> None:
    """Sin matplotlib se calcula todo y no se dibuja nada."""
    try:
        func(*args, **kw)
    except ImportError:
        pass


def _figuras_canal(outdir: Path, r: dict) -> None:
    try:
        plt = _plt()
    except ImportError:
        return
    zib = abs(inverse_barometer(100.0))
    s = r["_series"]
    th = s["t"] / 3600.0
    esc = max(float(np.max(np.abs(s["W_P"]))), 1e-300)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9),
                                 layout="constrained")
    a1.plot(th, (s["E"] - s["E"][0]) / esc, "-", color="navy",
            label=r"$E(t) - E(0)$")
    a1.plot(th, s["W_P"] / esc, "--", color="darkorange",
            label=r"$W_P(t)$, work of the pressure forcing")
    a1.plot(th, s["B"] / esc, "-", color="crimson", lw=1.0,
            label=r"$D_{num} = W_P - [E - E(0)]$")
    a1.axhline(0.0, color="0.6", lw=0.6)
    a1.set_xlabel("t [h]")
    a1.set_ylabel(r"energy / max$|W_P|$")
    a1.set_title("Energy budget, closed 600 × 200 km channel, F = 1")
    a1.legend(frameon=False, fontsize=7)
    a2.plot(th, (s["M"] - s["M"][0]) / s["M"][0], "-", color="teal")
    a2.set_xlabel("t [h]")
    a2.set_ylabel(r"$(M - M_0)/M_0$")
    a2.set_title("Mass")
    a2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    _guardar_fig(fig, outdir / "fig6_energy_mass_2d.png")

    x, y = r["_xy"]
    fotos = r["_snaps"]
    vm = max(float(np.max(np.abs(z))) for z in fotos.values()) / zib
    fig, axs = plt.subplots(3, 2, figsize=(10, 7.2), layout="constrained",
                            sharex=True, sharey=True)
    for ax, (t, z) in zip(axs.ravel(), fotos.items()):
        pcm = ax.pcolormesh(x / 1e3, y / 1e3, z / zib, cmap="RdBu_r",
                            vmin=-vm, vmax=vm, shading="nearest",
                            rasterized=True)
        ax.plot([(r["_x0"] + r["_U"] * t) / 1e3],
                [0.5 * (y[0] + y[-1]) / 1e3], "k+", ms=7)
        ax.set_title(f"t = {t / 3600:.2f} h", fontsize=9)
        ax.set_aspect("equal")
    for ax in axs[-1]:
        ax.set_xlabel("x [km]")
    for ax in axs[:, 0]:
        ax.set_ylabel("y [km]")
    fig.colorbar(pcm, ax=axs, label=r"$\zeta/|\zeta_{IB}|$", shrink=0.8)
    fig.suptitle("Isotropic Gaussian disturbance at F = 1, closed channel "
                 "(+: disturbance centre)")
    _guardar_fig(fig, outdir / "fig7_snapshots_2d.png")

    lt, ln = r["_line"]
    zz = ln / zib
    vm = float(np.max(np.abs(zz)))
    fig, ax = plt.subplots(figsize=(5.6, 4.2), layout="constrained")
    pcm = ax.pcolormesh(x / 1e3, lt / 3600, zz, cmap="RdBu_r", vmin=-vm,
                        vmax=vm, shading="nearest", rasterized=True)
    ax.plot((r["_x0"] + r["_U"] * lt) / 1e3, lt / 3600, "k-", lw=1.0,
            label="disturbance centre")
    ax.set_xlabel("x [km]")
    ax.set_ylabel("t [h]")
    ax.set_title("Centre-line Hovmöller, 2D closed channel, F = 1",
                 fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.colorbar(pcm, ax=ax, label=r"$\zeta/|\zeta_{IB}|$")
    _guardar_fig(fig, outdir / "fig8_hovmoller_2d.png")


def _rampa_c2(dx: float, fondo: str, n_man=None) -> dict:
    """Canal de 600 x 100 km con un frente a U = 10 m/s: fondo plano a la
    profundidad resonante o rampa transversal de 20 a 150 m."""
    LX, LY, U, dp, sig = 6.0e5, 1.0e5, 10.0, 100.0, 2.0e4
    nx, ny = int(round(LX / dx)), int(round(LY / dx))
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    _, Y = np.meshgrid(x, y)
    h_res = resonant_depth(U)
    h0 = np.full((ny, nx), h_res) if fondo == "flat" else \
        20.0 + (150.0 - 20.0) * (Y / LY)
    dom = Domain(x=x, y=y, bathymetry=h0, lat0_deg=78.0)
    pres = MovingPressureFront2D(amplitude=dp, sigma=sig, speed=U,
                                 heading_deg=0.0, x0=-3.0 * sig, y0=0.0)
    fr = ManningFriction(n=float(n_man), g=TITAN.g) if n_man else None
    s = NativeFVMSolver2D(order=2)
    z = np.zeros_like(h0)
    s.initialize(dom, State(z.copy(), z.copy(), z.copy()),
                 ForcingBundle(pressure=pres, friction=fr,
                               coriolis_enabled=False),
                 SolverConfig(cfl=0.4, bc={"west": "transmissive",
                                           "east": "transmissive",
                                           "south": "reflective",
                                           "north": "reflective"}))
    franja = (np.abs(h0 - h_res) < FRANJA * h_res) if fondo != "flat" \
        else np.ones_like(h0, dtype=bool)
    zib = abs(inverse_barometer(dp))
    semi = 3.0 * sig
    t_end = (LX + 6.0 * sig) / U
    env = np.zeros_like(h0)
    mejor = 0.0
    while s.state.t < t_end:
        dt = min(s.compute_stable_dt(), t_end - s.state.t)
        if dt <= 0.0:
            break
        s.step(dt)
        az = np.abs(s.state.zeta)
        np.maximum(env, az, out=env)
        xc = float(-pres.signed_distance(np.array([0.0]), np.array([0.0]),
                                         s.state.t)[0])
        i0, i1 = np.searchsorted(x, [xc - semi, xc + semi])
        sub = np.where(franja[:, i0:i1], az[:, i0:i1], -1.0)
        if sub.size:
            mejor = max(mejor, float(sub.max()))
    a = env / zib
    return {"dx_m": dx, "bed": fondo, "manning_n": n_man,
            "A_envelope_max": float(np.max(a[franja])),
            "A_track": mejor / zib, "h_res_m": float(h_res),
            "_amp": a.astype(np.float32), "_xy": (x, y), "_depth": h0}


def exp_pendiente_transversal(outdir: Path) -> dict:
    """Fondo plano frente a pendiente transversal (un solo caso), a dx = 1 km
    con comprobacion a 1.25 km."""
    log("[rev] fondo plano frente a pendiente transversal (4 corridas)")
    corr = {f"{b}_dx{int(dx)}": _rampa_c2(dx, b)
            for dx in (1.0e3, 1.25e3) for b in ("flat", "ramp")}
    out = {"runs": {k: _sin_privados(v) for k, v in corr.items()}}
    for dx in (1000, 1250):
        f, r = corr[f"flat_dx{dx}"], corr[f"ramp_dx{dx}"]
        out[f"ratio_envelope_dx{dx}"] = r["A_envelope_max"] / \
            f["A_envelope_max"]
        out[f"ratio_track_dx{dx}"] = r["A_track"] / f["A_track"]
    f, r = corr["flat_dx1000"], corr["ramp_dx1000"]
    _dibuja(mf.figura_rampa, outdir, *r["_xy"], f["_amp"], r["_amp"],
            r["_depth"], r["h_res_m"], FRANJA)
    return out


def exp_friccion_manning(canal: dict, pendiente: dict) -> dict:
    """Sensibilidad a la friccion de Manning (dos valores terrestres de n,
    parametros libres) en el canal 2D cerrado y en la rampa transversal."""
    log("[rev] friccion de Manning (4 corridas)")
    out = {"n_values": [N_MANNING_BAJO[0], N_MANNING_ALTO[0]], "runs": {}}
    q0c1 = canal["W200"]
    q0c2 = pendiente["runs"]["ramp_dx1000"]
    for n in out["n_values"]:
        c1 = _sin_privados(_canal_2d(2.0e5, 1.0e3, 0.45, 4.0e5, n_man=n))
        c2 = _sin_privados(_rampa_c2(1.0e3, "ramp", n_man=n))
        out["runs"][f"channel_n{n:g}"] = c1
        out["runs"][f"ramp_n{n:g}"] = c2
        out[f"reduction_channel_A_track_n{n:g}"] = \
            (q0c1["A_track"] - c1["A_track"]) / q0c1["A_track"]
        out[f"reduction_ramp_A_track_n{n:g}"] = \
            (q0c2["A_track"] - c2["A_track"]) / q0c2["A_track"]
        out[f"reduction_ramp_envelope_n{n:g}"] = \
            (q0c2["A_envelope_max"] - c2["A_envelope_max"]) / \
            q0c2["A_envelope_max"]
    return out


# ---------------------------------------------------------------------------
# Figuras adicionales de la validacion (sin corridas nuevas)
# ---------------------------------------------------------------------------
def perfil_presa(nx: int = 400) -> dict:
    """Perfil de la rotura de presa en t = 100 s y su solucion exacta: el
    mismo montaje que exp_dambreak de run_all.py."""
    L, x0, lecho, izq, der, t_end = 1.0e4, 5.0e3, 100.0, 200.0, 100.0, 100.0
    dom = flat_channel(L, nx, lecho)
    r = run_to(dom, step_state(dom, izq, der, x0),
               ForcingBundle(coriolis_enabled=False),
               SolverConfig(cfl=0.45, bc=TRANS), t_end=t_end,
               sample_every=10 ** 9)
    h_ex, _ = dam_break_exact(dom.x, t_end, izq, der, TITAN.g, x0=x0)
    return {"x": dom.x, "h": r.state.zeta + lecho, "h_exact": h_ex,
            "t": t_end}


def fig_dambreak(outdir: Path, db: dict, reducida: bool = False) -> None:
    try:
        plt = _plt()
    except ImportError:
        return
    n = np.array(db["resolutions"], float)
    e = np.array(db["l1_errors"], float)
    fig, ax = plt.subplots(figsize=(4.6, 3.8), layout="constrained")
    ax.loglog(n, e, "o-", color="crimson", ms=4,
              label=f"HLLC + MUSCL-minmod  [p = {db['l1_order']:.3f}]")
    ax.loglog(n, e[0] * (n / n[0]) ** -1.0, "k:", lw=0.9, label="slope $-1$")
    ax.set_xlabel("Number of cells $n_x$")
    ax.set_ylabel(r"$L_1$ error in $h$ [m$^2$]")
    ax.set_title("Dam break: convergence to the exact solution")
    ax.legend(frameon=False, fontsize=7.5)
    _guardar_fig(fig, outdir / ("fig10_dambreak_convergence"
                                + ("_reduced" if reducida else "") + ".png"))


# ---------------------------------------------------------------------------
# Orquestacion
# ---------------------------------------------------------------------------
def guarda_parcial(outdir: Path, numeros: dict) -> None:
    """Escritura parcial tras cada seccion: una corrida interrumpida conserva
    lo calculado y puede reanudarse con --resume."""
    (outdir / "numbers.partial.json").write_text(
        json.dumps(numeros, indent=2, sort_keys=True), encoding="utf-8",
        newline="\n")


def corre_revision(numeros: dict, outdir: Path, quick: bool) -> None:
    """Anade a `numeros` las secciones de la revision, guardando tras cada una.
    Las que ya esten en `numeros` (reanudacion) no se recalculan."""
    def seccion(clave: str, func, *args):
        if clave in numeros:
            log(f"[rev] {clave}: ya calculada (reanudacion)")
            return numeros[clave]
        numeros[clave] = func(*args)
        guarda_parcial(outdir, numeros)
        return numeros[clave]

    # --- secciones baratas: en los dos modos ------------------------------
    seccion("rotation_90", exp_rotacion_90)
    seccion("conservation_2d", exp_conservacion_2d)
    seccion("limiter_control_mc", exp_control_limitador)
    seccion("cfl_sensitivity_1d", exp_sensibilidad_cfl_1d)
    seccion("hovmoller_1d", exp_hovmoller_1d, outdir)
    gem = seccion("twin_1d", exp_gemelo_1d)
    seccion("energy_budget_1d", exp_balance_1d)
    mms = seccion("mms_norms", exp_normas_mms)
    _dibuja(mf.figura_mms, outdir, mms)
    # El modo rapido solo tiene cuatro mallas: sus figuras de convergencia de
    # la rotura de presa llevan "_reduced" en el nombre.
    fig_dambreak(outdir, numeros["gate3_dambreak"], reducida=quick)
    _dibuja(mf.figura_presa, outdir, perfil_presa(),
            numeros["gate3_dambreak"], reducida=quick)
    if quick:
        return
    # --- secciones costosas: solo en el modo completo ---------------------
    pico = seccion("peak_exact_ladder", exp_escalera_pico)
    _dibuja(mf.figura_error_pico, outdir, pico, numeros["limiter_control_mc"])
    b100 = seccion("sweep_dx100", exp_barrido_dx100)
    lig = seccion("bound_vs_exact", exp_ligada_frente_a_exacta,
                  numeros["gate5_sweep"], b100)
    exacta = seccion("sweep_exact_curve", exp_curva_exacta, lig)
    _dibuja(mf.figura_barrido, outdir, b100, exacta,
            numeros["gate5_sweep"]["resonance_speed"])
    seccion("density_sensitivity", exp_densidad)
    seccion("inverse_barometer_2d", exp_barometro_inverso_2d)
    if "cfl_sensitivity_2d" in numeros:
        log("[rev] cfl_sensitivity_2d: ya calculada (reanudacion)")
        c4 = numeros["cfl_sensitivity_2d"]
    else:
        c4, _ = exp_sensibilidad_cfl_2d()
        numeros["cfl_sensitivity_2d"] = c4
        guarda_parcial(outdir, numeros)
    canal = seccion("channel_2d", exp_canal_2d, c4, gem)
    figuras_del_canal(outdir, numeros)
    pend = seccion("transverse_slope", exp_pendiente_transversal, outdir)
    seccion("friction_manning", exp_friccion_manning, canal, pend)
