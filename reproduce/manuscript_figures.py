"""
manuscript_figures.py — Paper 1: figures of the revised manuscript
==================================================================
Solo DIBUJA: no corre ninguna simulacion. Recibe numeros y campos ya
calculados por reproduce_revision.py (o leidos de disco) y escribe cada figura
en PNG a 300 dpi y en PDF.

Todas se dibujan a su TAMANO FINAL de impresion (140 o 190 mm de ancho), para
que el cuerpo de letra que se fija aqui sea el que se lee en la pagina: al
menos 7 pt, y 6 pt en subindices y superindices (guia general de figuras de
Elsevier). Los mapas de color van rasterizados dentro del PDF a 500 dpi.

Reglas comunes: sin titulos ni supertitulos (los parametros van al pie, cuyo
texto esta en el README); paneles rotulados (a), (b)...; ordenes y porcentajes
con tres cifras significativas; ortografia -ize.

Las figuras 1, 3, 4 y 7 del manuscrito se pueden redibujar en segundos desde
los resultados guardados, sin repetir ninguna corrida:

    python reproduce/manuscript_figures.py --saved expected_outputs --outdir X

Comentarios en espanol; texto de las figuras en ingles.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MM = 1.0 / 25.4
ANCHO_1_5, ANCHO_2 = 140.0 * MM, 190.0 * MM      # anchos de columna [in]
PT_MIN, PT_MIN_SUB = 7.0, 6.0
DPI_PNG, DPI_PDF = 300, 500
# Los rotulos con sub o superindices necesitan 8.6 pt: matplotlib los reduce
# por 0.7, y 0.7 * 8.6 = 6.02 pt.
PT_SUB = 8.6
ESTILO = {"font.size": 8.0, "axes.labelsize": 8.6, "axes.titlesize": 8.6,
          "xtick.labelsize": 7.6, "ytick.labelsize": 7.6,
          "legend.fontsize": 7.6, "axes.linewidth": 0.7,
          "xtick.major.width": 0.7, "ytick.major.width": 0.7,
          "lines.linewidth": 1.2}

SERIES = "energy_budget_series.json"
FIG_MMS = "fig11_mms_norms"
FIG_PRESA = "fig12_dambreak_profile_convergence"
FIG_PICO = "fig13_peak_error_vs_resolution"
FIG_ENERGIA = "fig14_energy_budget_1d_2d"
FIG_CANAL = "fig15_snapshots_hovmoller_2d"
FIG_RAMPA = "fig9_flat_vs_transverse_slope"
FIG_BARRIDO = "fig16_speed_sweep_dx100"
FIG_HOVMOLLER = "fig5_hovmoller_1d"

# Figura 8: no se marca la posicion del maximo mientras max|zeta| no llegue a
# esta fraccion de |zeta_IB|. En t = 0 el campo es nulo y el maximo caeria en
# la primera celda de la zona medida, que no es una posicion fisica.
UMBRAL_POSICION = 0.01


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def tamanos_de_letra(fig) -> tuple[float, float]:
    """Cuerpo minimo del texto normal y de los sub/superindices [pt]. La figura
    esta a tamano final, asi que es el cuerpo impreso."""
    import matplotlib.text as mtext
    fig.canvas.draw()
    normal, sub = [], []
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        if not s.strip() or not t.get_visible():
            continue
        normal.append(t.get_fontsize())
        if "$" in s and ("_" in s or "^" in s):
            sub.append(0.7 * t.get_fontsize())
    return min(normal), min(sub, default=float("inf"))


def _guardar(fig, outdir: Path, nombre: str) -> None:
    """PNG + PDF sin sello temporal. Avisa si la letra baja del minimo."""
    import matplotlib.pyplot as plt
    normal, sub = tamanos_de_letra(fig)
    aviso = "" if normal >= PT_MIN and sub >= PT_MIN_SUB else \
        f"  AVISO: letra por debajo del minimo ({normal:.1f}/{sub:.1f} pt)"
    fig.savefig(outdir / f"{nombre}.png", dpi=DPI_PNG)
    fig.savefig(outdir / f"{nombre}.pdf", dpi=DPI_PDF,
                metadata={"CreationDate": None})
    plt.close(fig)
    print(f"[figura] {nombre}.png (+ .pdf){aviso}", flush=True)


def _panel(ax, letra: str, rotulo: str = "") -> None:
    """Letra del panel y, si hace falta, lo que lo distingue de los demas."""
    ax.set_title(f"({letra}) {rotulo}".rstrip(), loc="left")


def cifras3(v: float) -> str:
    """Tres cifras significativas, con los ceros finales: 2.01, 0.958, 1.60."""
    return f"{v:#.3g}"


def _pot10(v: float) -> str:
    """6.43e4 -> '6.43 \\times 10^{4}' para mathtext."""
    e = int(np.floor(np.log10(abs(v))))
    return rf"{v / 10.0 ** e:.2f} \times 10^{{{e}}}"


# ---------------------------------------------------------------------------
# Figura 1: solucion manufacturada, tres normas
# ---------------------------------------------------------------------------
def figura_mms(outdir: Path, mms: dict) -> None:
    """Error de h normalizado por el de la malla mas gruesa, en (a) L1, (b) L2
    y (c) Linf. Una sola leyenda, con los tres ordenes ajustados."""
    plt = _plt()
    ns = np.array(mms["resolutions"], float)
    casos = {"1d_none": ("1D, unlimited", "o-", "navy"),
             "2d_none": ("2D, unlimited", "s-", "teal"),
             "2d_mc": ("2D, MC", "^-", "darkorange"),
             "2d_minmod": ("2D, minmod", "v-", "crimson"),
             "2d_order1": ("2D, first order (control)", "d-", "0.5")}
    normas = (("L1", r"$L_1$"), ("L2", r"$L_2$"), ("Linf", r"$L_\infty$"))
    with plt.rc_context(ESTILO):
        fig, axs = plt.subplots(1, 3, figsize=(ANCHO_2, 92 * MM),
                                layout="constrained", sharey=True)
        for ax, letra, (norma, rotulo) in zip(axs, "abc", normas):
            for caso, (nombre, estilo, color) in casos.items():
                e = np.array(mms[caso][f"{norma}_h"])
                orden = " / ".join(cifras3(mms[caso][f"order_{q}_h"])
                                   for q, _ in normas)
                ax.loglog(ns, e / e[0], estilo, color=color, ms=4, lw=1.1,
                          label=f"{nombre}: {orden}")
            for p, trazo in ((1, ":"), (2, "--")):
                ax.loglog(ns[[0, -1]], (ns[[0, -1]] / ns[0]) ** -p, trazo,
                          color="black", lw=0.8, label=f"reference slope {p}")
            ax.set_xticks(ns)
            ax.set_xticks([], minor=True)
            ax.set_xticklabels([f"{int(v)}" for v in ns])
            ax.set_xlabel("cells per direction N")
            _panel(ax, letra, rotulo)
        yt = (1, 0.3, 0.1, 0.03, 0.01)
        axs[0].set_yticks(yt)
        axs[0].set_yticklabels([f"{v:g}" for v in yt])
        axs[0].set_yticks([], minor=True)
        axs[0].set_ylabel("normalized error, ε(N)/ε(32)")
        manejos, textos = axs[0].get_legend_handles_labels()
        leyenda = fig.legend(
            manejos, textos, loc="outside lower center", ncols=3,
            frameon=False, title="scheme: fitted order in "
            r"$L_1$ / $L_2$ / $L_\infty$")
        leyenda.get_title().set_fontsize(PT_SUB)
        _guardar(fig, outdir, FIG_MMS)


# ---------------------------------------------------------------------------
# Figura 2: rotura de presa, perfil y convergencia
# ---------------------------------------------------------------------------
def figura_presa(outdir: Path, perfil: dict, presa: dict,
                 reducida: bool = False) -> None:
    """(a) perfil numerico frente a la solucion exacta de Riemann; (b) error L1
    frente al numero de celdas. `reducida` marca en el nombre la version del
    modo rapido, que solo tiene cuatro mallas."""
    plt = _plt()
    with plt.rc_context(ESTILO):
        fig, (a, b) = plt.subplots(1, 2, figsize=(ANCHO_2, 72 * MM),
                                   layout="constrained")
        a.plot(perfil["x"] / 1e3, perfil["h_exact"], "k-", lw=1.5,
               label="exact Riemann solution")
        a.plot(perfil["x"] / 1e3, perfil["h"], "--", color="crimson",
               label=f"numerical, {perfil['x'].size} cells")
        a.set_xlabel("x [km]")
        a.set_ylabel("depth h [m]")
        a.legend(frameon=False)
        _panel(a, "a")

        n = np.array(presa["resolutions"], float)
        e = np.array(presa["l1_errors"], float)
        b.loglog(n, e, "o-", color="crimson", ms=4,
                 label="numerical, fitted order "
                 + cifras3(presa["l1_order"]))
        b.loglog(n, e[0] * n[0] / n, ":", color="0.35", lw=1.0,
                 label="reference slope 1")
        b.set_xticks(n)
        b.set_xticklabels([f"{int(v)}" for v in n])
        b.set_xticks([], minor=True)
        yt = [v for v in (300, 1000, 3000, 10000)
              if 0.9 * e.min() <= v <= 1.3 * e.max()]
        b.set_yticks(yt)
        b.set_yticklabels([f"{v}" for v in yt])
        b.set_yticks([], minor=True)
        b.set_ylim(0.75 * e.min(), 1.6 * e.max())
        b.set_xlabel("number of cells")
        b.set_ylabel(r"$L_1$ error in h [m$^2$]")
        b.legend(frameon=False)
        _panel(b, "b")
        _guardar(fig, outdir, FIG_PRESA + ("_reduced" if reducida else ""))


# ---------------------------------------------------------------------------
# Figura 3: error del pico resonante frente a la resolucion
# ---------------------------------------------------------------------------
def figura_error_pico(outdir: Path, escalera: dict, limitador: dict) -> None:
    """Error relativo del pico frente a la solucion exacta lineal contra
    sigma/dx: minmod y MC en el limite lineal, y minmod con dP = +100 Pa."""
    plt = _plt()
    lin, fin = escalera["by_delta_p"]["0.01"], escalera["by_delta_p"]["100"]
    sx = np.array(lin["sigma_over_dx"], float)
    e_lin = 100.0 * np.array(lin["rel_err_vs_exact"])
    e_fin = 100.0 * np.array(fin["rel_err_vs_exact"])
    sm = np.array([r["sigma_over_dx"] for r in limitador["rows"]], float)
    e_mc = 100.0 * np.array([r["rel_err_mc"] for r in limitador["rows"]])
    desfase = 100.0 * fin["detuning_vs_exact_5level"]
    with plt.rc_context(ESTILO):
        fig, ax = plt.subplots(figsize=(ANCHO_1_5, 98 * MM),
                               layout="constrained")
        # Pendientes de referencia, en gris, separadas de los datos
        for p, y0, g in ((1, 11.0, np.array([50.0, 200.0])),
                         (2, 0.62, np.array([25.0, 100.0]))):
            ax.loglog(g, y0 * (g / g[0]) ** -p, "-", color="0.65", lw=0.9,
                      zorder=1)
            ax.text(g[0] * 0.95, y0, f"slope {p}", color="0.45", ha="right",
                    va="center", fontsize=7.6)
        ax.axhline(desfase, ls="--", color="navy", lw=0.9, zorder=1)
        ax.text(12.0, desfase * 0.93, "finite-amplitude offset at "
                f"+100 Pa: {cifras3(desfase)}%", color="navy", ha="left",
                va="top", fontsize=7.6)
        ax.loglog(sx, e_lin, "o-", color="crimson", ms=4.5,
                  label="minmod, linear limit (ΔP = 0.01 Pa)", zorder=4)
        ax.loglog(sm, e_mc, "^-", color="darkorange", ms=5,
                  label="MC, linear limit (ΔP = 0.01 Pa)", zorder=4)
        ax.loglog(sx, e_fin, "o-", color="navy", mfc="white", ms=5.5, lw=1.0,
                  label="minmod, ΔP = +100 Pa", zorder=3)
        ax.set_xticks(sx)
        ax.set_xticklabels([f"{v:g}" for v in sx])
        ax.set_xticks([], minor=True)
        yt = (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20)
        ax.set_yticks(yt)
        ax.set_yticklabels([f"{v:g}" for v in yt])
        ax.set_yticks([], minor=True)
        ax.set_xlim(11.0, 230.0)
        ax.set_ylim(0.032, 24.0)
        ax.set_xlabel("resolution σ/Δx")
        ax.set_ylabel(r"$(A_\mathrm{exact} - A)/A_\mathrm{exact}$ [%]",
                      fontsize=9)
        ax.legend(frameon=False, loc="lower left")
        _guardar(fig, outdir, FIG_PICO)


# ---------------------------------------------------------------------------
# Figura 4: balance de energia, 1D frente a 2D
# ---------------------------------------------------------------------------
def figura_energia(outdir: Path, series: dict, numeros: dict) -> None:
    """(a) canal cerrado 1D y (b) 2D: E - E0 y W_P frente a t/t_f, divididos
    por W_P(t_f), y D_num en el eje derecho, en % de W_P(t_f). El eje derecho
    es el izquierdo ampliado, con el mismo cero. (c) D_num/W_P en t_f frente al
    recorrido. (a) y (b) salen de las series de energy_budget_series.json."""
    plt = _plt()
    with plt.rc_context({**ESTILO, "legend.fontsize": PT_SUB}):
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(ANCHO_2, 74 * MM),
                                      layout="constrained")
        fig.get_layout_engine().set(wspace=0.05)
        y0, y1 = -0.06, 1.08
        tope = 3.0                       # 100 % a la izquierda = 3 % a la derecha
        for ax, letra, clave, rotulo in ((a, "a", "channel_1d", "1D"),
                                         (b, "b", "channel_2d_W200", "2D")):
            s = series[clave]
            t, e, w, d = (np.array(s[k]) for k in ("t", "E", "W_P", "D_num"))
            wf = w[-1]
            ax.axhline(0.0, color="crimson", lw=0.6, alpha=0.6, zorder=0)
            ax.plot(t / t[-1], (e - e[0]) / wf, "-", color="navy",
                    label=r"$E - E_0$")
            ax.plot(t / t[-1], w / wf, "--", color="darkorange",
                    label=r"$W_P$")
            der = ax.twinx()
            der.plot(t / t[-1], 100.0 * d / wf, "-", color="crimson",
                     label=r"$D_\mathrm{num}$ (right axis)")
            der.set_ylim(tope * y0, tope * y1)
            der.set_yticks([0, 1, 2, 3])
            der.tick_params(axis="y", colors="crimson")
            der.spines["right"].set_color("crimson")
            der.set_ylabel(r"$D_\mathrm{num}$ [% of $W_P(t_f)$]",
                           color="crimson", fontsize=9)
            ax.set_xlabel(r"$t/t_f$", fontsize=9)
            ax.set_xticks([0, 0.5, 1])
            ax.set_ylim(y0, y1)
            ax.text(0.04, 0.60, r"$W_P(t_f) =$" + "\n"
                    + rf"${_pot10(wf)}$" + "\n" + s["units_mathtext"],
                    transform=ax.transAxes, fontsize=PT_SUB, va="top")
            manejos = ax.get_lines()[1:] + der.get_lines()
            ax.legend(manejos, [m.get_label() for m in manejos],
                      frameon=False, loc="upper left", handlelength=1.4,
                      borderaxespad=0.2)
            _panel(ax, letra, rotulo)
        a.set_ylabel(r"$E - E_0$ and $W_P$, divided by $W_P(t_f)$",
                     fontsize=9)
        d = np.array([200, 400, 800])
        r1, r2 = numeros["energy_budget_1d"]["runs"], \
            numeros["cfl_sensitivity_2d"]["runs"]
        uno = [100 * r1[k]["D_num_over_W_P"] for k in ("E6", "E3", "E7")]
        dos = [100 * r2[f"cfl0.45_D{k}"]["D_num_final"]
               / r2[f"cfl0.45_D{k}"]["W_P_final"] for k in d]
        # Colores propios: en (a) y (b) el color distingue magnitudes
        c.plot(d, dos, "s--", color="teal", ms=4.5, label="2D")
        c.plot(d, uno, "o-", color="black", ms=4.5, label="1D")
        c.set_xticks(d)
        c.set_yticks(range(0, 21, 5))
        c.set_ylim(0, 20)
        c.set_xlabel("travel distance D [km]")
        c.set_ylabel(r"$D_\mathrm{num}/W_P$ at $t_f$ [%]", fontsize=9)
        c.legend(frameon=False, loc="upper left")
        _panel(c, "c")
        _guardar(fig, outdir, FIG_ENERGIA)


# ---------------------------------------------------------------------------
# Figura 5: instantaneas 2D y Hovmoller de la linea central
# ---------------------------------------------------------------------------
def figura_canal(outdir: Path, x: np.ndarray, y: np.ndarray, fotos: dict,
                 t_linea: np.ndarray, linea: np.ndarray, x0: float,
                 velocidad: float) -> None:
    """(a)-(f) zeta(x, y)/|zeta_IB| en seis instantes; (g) Hovmoller de la
    linea central con la trayectoria del centro. Una sola escala de color.
    `fotos` ({t: campo}) y `linea` ya vienen divididos por |zeta_IB|."""
    plt = _plt()
    vm = max(max(float(np.max(np.abs(z))) for z in fotos.values()),
             float(np.max(np.abs(linea))))
    ext = [(x[0] - 0.5 * (x[1] - x[0])) / 1e3,
           (x[-1] + 0.5 * (x[1] - x[0])) / 1e3]
    mapa = dict(cmap="RdBu_r", vmin=-vm, vmax=vm, shading="nearest",
                rasterized=True)
    with plt.rc_context(ESTILO):
        fig = plt.figure(figsize=(ANCHO_2, 176 * MM), layout="constrained")
        gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1.9])
        ejes = []
        for k, (t, z) in enumerate(fotos.items()):
            ax = fig.add_subplot(gs[k // 2, k % 2],
                                 sharex=ejes[0] if ejes else None,
                                 sharey=ejes[0] if ejes else None)
            pcm = ax.pcolormesh(x / 1e3, y / 1e3, z, **mapa)
            ax.plot([(x0 + velocidad * t) / 1e3],
                    [0.5 * (y[0] + y[-1]) / 1e3], "k+", ms=7, mew=1.0)
            ax.set_aspect("equal")
            _panel(ax, "abcdef"[k], f"t = {t / 3600:.2f} h")
            if k % 2 == 0:
                ax.set_ylabel("y [km]")
            else:
                ax.tick_params(labelleft=False)
            if k < 4:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("x [km]")
            ejes.append(ax)
        h = fig.add_subplot(gs[3, :])
        h.pcolormesh(x / 1e3, t_linea / 3600, linea, **mapa)
        h.plot((x0 + velocidad * t_linea) / 1e3, t_linea / 3600, "k-",
               lw=0.9, label="disturbance centre")
        h.set_xlim(*ext)
        h.set_xlabel("x [km]")
        h.set_ylabel("t [h]")
        h.legend(frameon=False, loc="upper left")
        _panel(h, "g")
        cb = fig.colorbar(pcm, ax=[*ejes, h], shrink=0.6, aspect=32,
                          pad=0.015)
        cb.set_label(r"$\zeta/|\zeta_{IB}|$", fontsize=9.5)
        _guardar(fig, outdir, FIG_CANAL)


# ---------------------------------------------------------------------------
# Figura 6: fondo plano frente a rampa transversal
# ---------------------------------------------------------------------------
def figura_rampa(outdir: Path, x: np.ndarray, y: np.ndarray,
                 plano: np.ndarray, rampa: np.ndarray, fondo: np.ndarray,
                 h_res: float, franja: float) -> None:
    """Envolvente de |zeta|/|zeta_IB| (a) a la profundidad resonante y (b)
    sobre la rampa, con la isobata h_res y los limites de la franja
    |h - h_res| < franja * h_res. `fondo` es la profundidad de la rampa."""
    plt = _plt()
    vm = max(float(plano.max()), float(rampa.max()))
    with plt.rc_context(ESTILO):
        fig, axs = plt.subplots(2, 1, figsize=(ANCHO_2, 112 * MM),
                                layout="constrained", sharex=True)
        for ax, campo, rotulo in (
                (axs[0], plano, r"(a) uniform depth $h = h_{res}$ = "
                 f"{h_res:.2f} m"),
                (axs[1], rampa, "(b) transverse ramp, 20 → 150 m")):
            pcm = ax.pcolormesh(x / 1e3, y / 1e3, campo, cmap="viridis",
                                vmin=0, vmax=vm, shading="nearest",
                                rasterized=True)
            ax.text(0.012, 0.95, rotulo, transform=ax.transAxes, va="top",
                    color="white", fontsize=9)
            ax.set_ylabel("y [km]")
        b = axs[1]
        b.contour(x / 1e3, y / 1e3, fondo, colors="white", linewidths=0.9,
                  levels=[(1 - franja) * h_res, h_res, (1 + franja) * h_res],
                  linestyles=["--", "-", "--"])
        # La rampa solo depende de y: la isobata es una recta
        b.text(1.006, float(np.interp(h_res, fondo[:, 0], y / 1e3)),
               "$h_{res}$", transform=b.get_yaxis_transform(), va="center",
               fontsize=10)
        b.set_xlabel("x [km]")
        cb = fig.colorbar(pcm, ax=axs, shrink=0.85, aspect=28, pad=0.015)
        cb.set_label(r"max$_t\,|\zeta|/|\zeta_{IB}|$", fontsize=9.5)
        _guardar(fig, outdir, FIG_RAMPA)


# ---------------------------------------------------------------------------
# Figura 7: barrido de velocidades a dx = 100 m
# ---------------------------------------------------------------------------
def figura_barrido(outdir: Path, barrido: dict, exacta: dict,
                   c: float) -> None:
    """Amplificacion frente a la velocidad de la perturbacion: maximo en la
    ventana de 3 sigma y maximo global a dx = 100 m, solucion exacta
    transitoria lineal y factor estacionario 1/|1 - F^2|."""
    plt = _plt()
    u = np.array(barrido["speeds"])
    with plt.rc_context(ESTILO):
        fig, ax = plt.subplots(figsize=(ANCHO_1_5, 98 * MM),
                               layout="constrained")
        ymax = 13.2
        uu = np.linspace(u.min(), u.max(), 2001)
        with np.errstate(divide="ignore"):
            est = 1.0 / np.abs(1.0 - (uu / c) ** 2)
        est[est > ymax] = np.nan                    # recorte cerca de F = 1
        ax.axvline(c, color="0.55", lw=0.8, zorder=0)
        ax.text(c - 0.12, 0.35, "U = c", rotation=90, ha="right",
                va="bottom", color="0.35", fontsize=7.6)
        ax.plot(uu, est, "--", color="0.45", lw=0.8,
                label=r"steady factor $1/|1 - F^2|$")
        ax.plot(exacta["speeds"], exacta["exact_bound"], "-", color="navy",
                lw=1.1, label="exact transient solution, within ±3σ")
        ax.plot(u, barrido["amplification"], "s", color="darkorange",
                mfc="none", ms=6.5, mew=1.0, label="numerical, global maximum")
        ax.plot(u, barrido["bound_amplification"], "o", color="crimson",
                ms=3.4, label="numerical, within ±3σ")
        ax.set_xlim(1.5, 20.5)
        ax.set_ylim(0, ymax)
        ax.set_xticks(range(2, 21, 2))
        ax.set_xlabel(r"disturbance speed U [m s$^{-1}$]")
        ax.set_ylabel(r"amplification A = max$|\zeta|/|\zeta_{IB}|$")
        sup = ax.secondary_xaxis("top", functions=(lambda v: v / c,
                                                   lambda f: f * c))
        sup.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
        sup.set_xlabel("Froude number F = U/c")
        ax.legend(frameon=False, loc="upper left", fontsize=PT_SUB)
        _guardar(fig, outdir, FIG_BARRIDO)


# ---------------------------------------------------------------------------
# Figura 8: Hovmoller 1D a tres velocidades
# ---------------------------------------------------------------------------
def posiciones(s: dict, cual: str, sigma: float) -> np.ndarray:
    """Posicion del maximo (`cual` = x_global o x_window) lista para dibujarse
    como linea: NaN donde max|zeta| < UMBRAL_POSICION |zeta_IB|, y tambien
    donde el maximo salta mas de sigma entre dos muestras (pasa de un lobulo a
    otro), para no unir los dos tramos con un trazo que no existe."""
    xm = np.array(s[cual], float)
    i = np.arange(xm.size)
    amp = np.abs(s["zeta"])[i, np.searchsorted(s["x"], xm)]
    xm[amp < UMBRAL_POSICION] = np.nan
    salto = np.abs(np.diff(xm - s["xc"])) > sigma
    xm[1:][salto] = np.nan
    return xm


def figura_hovmoller_1d(outdir: Path, series: dict, sigma: float) -> None:
    """zeta/|zeta_IB| en (x, t) para tres velocidades, con el centro de la
    perturbacion, el maximo en la ventana de 3 sigma (linea dorada gruesa y
    translucida) y el global (verde, fina, encima). `series`: {F: (U, s)}."""
    plt = _plt()
    with plt.rc_context(ESTILO):
        fig, axs = plt.subplots(1, 3, figsize=(ANCHO_2, 106 * MM),
                                layout="constrained")
        fig.get_layout_engine().set(wspace=0.04)
        for ax, letra, (froude, (u, s)) in zip(axs, "abc", series.items()):
            th = s["t"] / 3600.0
            vm = float(np.max(np.abs(s["zeta"])))
            pcm = ax.pcolormesh(s["x"] / 1e3, th, s["zeta"], cmap="RdBu_r",
                                vmin=-vm, vmax=vm, shading="nearest",
                                rasterized=True)
            ax.plot(s["xc"] / 1e3, th, "k-", lw=0.9, zorder=3,
                    label="disturbance centre")
            ax.plot(posiciones(s, "x_window", sigma) / 1e3, th, "-",
                    color="gold", lw=3.2, alpha=0.7, zorder=2,
                    solid_capstyle="butt",
                    label=r"max $|\zeta|$ within ±3σ")
            ax.plot(posiciones(s, "x_global", sigma) / 1e3, th, "-",
                    color="limegreen", lw=1.0, zorder=4,
                    label=r"global max $|\zeta|$")
            ax.set_xlabel("x [km]")
            ax.set_xticks([0, 200, 400, 600])
            ax.set_ylabel("t [h]")
            vel = (f"c = {u:.2f}" if abs(froude - 1.0) < 1e-12
                   else f"{u:.0f}")
            _panel(ax, letra,
                   rf"F = {froude:.2f} (U = {vel} m s$^{{-1}}$)")
            cb = fig.colorbar(pcm, ax=ax, orientation="horizontal",
                              shrink=0.9, aspect=24, pad=0.02)
            cb.set_label(r"$\zeta/|\zeta_{IB}|$", fontsize=9.5)
            cb.locator = plt.MaxNLocator(5, symmetric=True)
            cb.update_ticks()
        manejos, textos = axs[0].get_legend_handles_labels()
        fig.legend(manejos, textos, loc="outside lower center", ncols=3,
                   frameon=False)
        _guardar(fig, outdir, FIG_HOVMOLLER)


# ---------------------------------------------------------------------------
# Redibujo desde los resultados guardados (sin ninguna corrida)
# ---------------------------------------------------------------------------
def desde_guardados(guardado: Path, outdir: Path) -> None:
    n = json.loads((guardado / "numbers.json").read_text(encoding="utf-8"))
    s = json.loads((guardado / SERIES).read_text(encoding="utf-8"))
    outdir.mkdir(parents=True, exist_ok=True)
    figura_mms(outdir, n["mms_norms"])
    figura_error_pico(outdir, n["peak_exact_ladder"], n["limiter_control_mc"])
    figura_energia(outdir, s, n)
    figura_barrido(outdir, n["sweep_dx100"], n["sweep_exact_curve"],
                   n["gate5_sweep"]["resonance_speed"])


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--saved", type=Path, required=True,
                    help="directorio con numbers.json y " + SERIES)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()
    desde_guardados(args.saved, args.outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
