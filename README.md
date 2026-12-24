# Paper 1 — Code snapshot v1.0.2 (immutable)

Frozen, self-contained snapshot of the TitanHydroPy code that produced every
figure and every simulation result of Paper 1, including the experiments added
in the major revision of the manuscript.

> **This directory is immutable.** The development code it was frozen from
> continues to evolve; this archive does not. `SHA256SUMS` and
> `tests/test_reproduction.py` enforce that.

## About this release

This archive accompanies the revised manuscript and contains everything needed
to regenerate its figures and its simulation results from scratch. The remaining
numbers of the manuscript are fits and ratios of the archived outputs, or
calculations with published values (its Tables 1 and 7 to 10), and can be
obtained with the formulas given in its text.

It **supersedes the issue tagged `v1.0.1`**. Corrections and additions to a
released archive are made by **reissuing** it under a new tag, never by editing
a release in place. Earlier issues remain available and unmodified.

**Nothing reported in `v1.0.1` changes.** All 158 quantities of the full run
and all 108 of the quick run are reproduced **bit for bit**: the build aborts if
any of them differs. What `v1.0.2` adds is new experiments, each under a new key
of `numbers.json`:

| key | what it adds |
|---|---|
| `peak_exact_ladder` | resonant peak at five resolutions (down to Δx = 50 m) and five pressure amplitudes, against the exact linear transient solution; Richardson extrapolation over the finest three levels |
| `limiter_control_mc` | the same peak with the monotonized-central limiter, in the linear limit |
| `sweep_dx100` | the full speed sweep at Δx = 100 m, the production resolution of the manuscript |
| `bound_vs_exact` | sweep response against the exact transient solution (and against the steady factor where it exists) |
| `sweep_exact_curve` | the same exact transient solution on a dense grid of speeds, to draw it as a curve (analytic, no simulation) |
| `mms_norms` | manufactured-solution errors in L1, L2 and L∞ for h, hu and hv |
| `cfl_sensitivity_1d`, `cfl_sensitivity_2d` | sensitivity to the time step (Courant number C = 0.45, 0.30, 0.20) and to the track length |
| `hovmoller_1d` | position of the response maximum relative to the disturbance centre |
| `twin_1d` | one-dimensional reference for the two-dimensional channel |
| `energy_budget_1d` | energy budget of the closed one-dimensional twin (the same budget as `channel_2d`) at three meshes, three Courant numbers and three track lengths |
| `rotation_90` | the 2D ↔ 1D consistency problem rotated by 90° |
| `conservation_2d` | conservation in a closed two-dimensional basin |
| `inverse_barometer_2d` | static inverted barometer with the isotropic two-dimensional Gaussian disturbance |
| `channel_2d` | closed 600 × 200 km and 600 × 400 km channels at F = 1: energy budget, mass, amplification, lateral-radiation loss against `twin_1d` |
| `transverse_slope` | uniform depth against a transverse slope (single case, two meshes) |
| `friction_manning` | sensitivity to a quadratic (Manning) bottom friction |
| `density_sensitivity` | sensitivity to the liquid density |

**A note on `channel_2d.W400`.** In the two-dimensional run with W = 400 km, and
only in that one, the work of the pressure forcing W_P is integrated between
sampled instants (about every fourth time step), not at every step. Its minimum
of D_num (`D_num_min` = −645.6, that is, −4.5×10⁻⁷ of `W_P_final`) is therefore a
quadrature artefact. `W_P_final` and `D_num_final` of that run carry the same
quadrature error; `A_track`, `A_final` and `E_final` do not depend on it. The
manuscript does not quote D_num for W = 400 km.

**`expected_outputs/numbers.json` is the source of truth for every number in this
archive — not this README.**

`expected_outputs/energy_budget_series.json` holds the two time series behind
Figure 4 of the manuscript (closed channel at Δx = 1 km, one- and
two-dimensional: t, E, W_P and D_num), so that the energy budget can be checked
without repeating the two-dimensional run. Their last values are, bit for bit,
the ones in `numbers.json`.

### The `TO_VERIFY` label

Every physical constant is stored in one module, `src/constants/titan_params.py`,
with its source and its verification status. A value whose source has not been
confirmed carries the label `TO_VERIFY`, which is written to the output of every
run that uses it (`meta.to_verify` in `numbers.json`). The constants so labelled
that affect the results are the liquid density and the reference range of
propagation speeds; the manuscript examines both in its Section 6.

- **Liquid density**, 450 kg m⁻³ (pure liquid methane). It sets the scale of the
  elevations; over 450–650 kg m⁻³ the amplification at F = 1 changes by 0.68 %
  (`density_sensitivity`).
- **Reference range of speeds**, 2–10 m s⁻¹ (`OBSERVED_FRONT_SPEED`). Despite the
  name of the constant it is not an observation: it was adopted as a proxy from
  the gust winds of simulated equatorial storms. It is used only in the coherence
  checks of Level C (Section 4.3 of the manuscript) and in the shaded band of
  `fig3_amplification_curve`, and no conclusion of the manuscript rests on it. The
  speeds available for the latitudes of the seas, 0.65–2 m s⁻¹, place the
  resonance condition at depths of 0.3–3 m, on the shallow margins, where the
  amplifications computed here do not apply (Section 6.5).

### Free parameters, flagged as such

Two values used here are **not data about Titan**:

- the Manning coefficients `N_MANNING_BAJO = 0.025` and
  `N_MANNING_ALTO = 0.050` s m⁻¹ᐟ³, the usual value in models of terrestrial
  tsunamis and twice that value, used only for the friction sensitivity;
- the density range `DENSITY_SENSITIVITY_RANGE = (450, 550, 650)` kg m⁻³, a
  design choice of the density sensitivity.

The Manning coefficients carry `TO_VERIFY` status and travel in
`numbers.json` under `meta.to_verify`. See `PROVENANCE.md` §5 and §5 bis.

### Two levels of reproducibility, and which one holds where

The **numbers** are reproduced bit for bit on the same platform. On another
machine, or with another compatible version of the dependencies, floating-point
operations may be ordered differently, and the reproduction test allows 1×10⁻⁹
relative; the quantities that must be zero are checked against exact zero. The
**images** are drawn from those numbers. That is the guarantee the science rests
on, and `expected_outputs/numbers.json` is where it is recorded.

The **bytes** of the figure files reproduce inside the pinned environment of
`requirements.txt`. Figure files are containers: a PNG is an encoded image and a
PDF is an encoded document, and the encoders live in the dependency chain. A
different version of an encoder can store the very same image as a different
byte stream, which is why `requirements.txt` pins the packages that determine
those bytes — including transitive ones nobody imports directly.

So if `sha256sum -c` reports a figure mismatch after you regenerate, check your
environment against `requirements.txt` before concluding that anything changed:
decode both files and compare the images. Identical images with different bytes
mean a different encoder, not a different result.

### A note on the dam-break L1 order

`l1_order` is the slope of a log–log fit over whatever resolutions it is given,
so it is a property of the **mesh ladder** as much as of the scheme. Over this
snapshot's full ladder (nx = 100…3200) it is **0.9970**; over `--quick`
(nx = 100…800) it is **0.9876**. A figure quoted without its ladder is
ambiguous, so this archive always states it.

## Run everything with one command

```bash
python reproduce/run_all.py
```

**Full mode, the default.** Regenerates **every figure and every simulation
result of the manuscript** into `outputs/`, including the two-dimensional runs. It
takes **about 2 h** on the reference
machine (Intel Core Ultra 7 155U laptop, one process; the two complete runs of
this release took 1 h 57 min and 1 h 52 min, and earlier runs on the same
machine up to 2 h 19 min). There is no network
access, no external data and no manual step. The run writes
`outputs/numbers.partial.json` after each section; an interrupted run can be
resumed with `--resume`, which skips the finished sections and does not redraw
the figures they had already written.

```bash
python reproduce/run_all.py --quick
```

**Quick mode** (**about 6 min** on the reference machine; the two complete
runs of this release took 5 min 45 s and 5 min 36 s, and earlier runs on the
same machine up to 10 min 35 s), used by the reproduction test.
The spread in both modes comes from the laptop's hybrid cores, not from the
computation: the two runs of each mode wrote byte-identical outputs.

- The sections of `v1.0.1` run at reduced resolutions, with their own reference,
  `expected_outputs/quick/numbers.json`.
- The inexpensive new sections run exactly as in full mode and give identical
  values: `rotation_90`, `conservation_2d`, `limiter_control_mc`,
  `cfl_sensitivity_1d`, `hovmoller_1d`, `twin_1d`, `energy_budget_1d` and
  `mms_norms`.
- **Quick mode does NOT reproduce** these keys of `numbers.json`:
  `peak_exact_ladder`, `sweep_dx100`, `bound_vs_exact`,
  `sweep_exact_curve`, `density_sensitivity`, `inverse_barometer_2d`, `cfl_sensitivity_2d`,
  `channel_2d`, `transverse_slope` and `friction_manning`.
- It does not produce `fig6`–`fig9` or `fig13`–`fig16` either, nor
  `energy_budget_series.json`. Use the full mode for those.
- **Its dam-break convergence figures are a reduced version**: four meshes
  instead of six, so the fitted order is 0.988 and not the 0.997 of the
  manuscript. Their file names end in `_reduced`
  (`fig10_dambreak_convergence_reduced`,
  `fig12_dambreak_profile_convergence_reduced`) so that they cannot be mistaken
  for the published ones.

To redraw Figures 1, 3, 4 and 7 of the manuscript in seconds from the saved
results, without any simulation:

```bash
python reproduce/manuscript_figures.py --saved expected_outputs --outdir outputs
```

### Install

```bash
python -m pip install -r requirements.txt
```

Only NumPy is required to compute; matplotlib is needed for the figures and is
optional (the run degrades gracefully without it). Python ≥ 3.10.

`requirements.txt` also pins the transitive packages that determine the **bytes**
of the figure files. Install from it if you intend to check the figure checksums;
for the numbers and the images alone, any compatible environment will do.

### Verify the snapshot

```bash
python -m pytest tests/test_reproduction.py -q
```

Checks three things:

- that modules load from this snapshot's `src/` and not from the live
  repository;
- that `SHA256SUMS` still matches;
- that a quick reproduction lands on the published numbers.

## Manuscript figures

File names keep their own numbering, which is not that of the manuscript:

| Manuscript | File | Printed width |
|---|---|---|
| Figure 1 | `fig11_mms_norms` | 190 mm |
| Figure 2 | `fig12_dambreak_profile_convergence` | 190 mm |
| Figure 3 | `fig13_peak_error_vs_resolution` | 140 mm |
| Figure 4 | `fig14_energy_budget_1d_2d` | 190 mm |
| Figure 5 | `fig15_snapshots_hovmoller_2d` | 190 mm |
| Figure 6 | `fig9_flat_vs_transverse_slope` | 190 mm |
| Figure 7 | `fig16_speed_sweep_dx100` | 140 mm |
| Figure 8 | `fig5_hovmoller_1d` | 190 mm |

They are drawn at their printed width, with lettering of at least 7 pt (6 pt in
subscripts and superscripts) and colour maps at 500 dpi inside the PDF. They
carry no titles: every parameter is in the caption text below.

### Caption text

As in the manuscript; C is the Courant number (`cfl` in the code).

**Figure 1.** Error in the depth h for a smooth manufactured solution, in the
(a) L₁, (b) L₂ and (c) L∞ norms, against the number of cells per direction N
(32 to 256). Each error is normalized by its value at N = 32. The legend gives
the orders fitted over the four meshes in the three norms. MC is the
monotonized-central limiter; the first-order scheme is a negative control.
Dotted and dashed lines: first- and second-order convergence.

**Figure 2.** Dam break under Titan gravity, with initial depths of 200 m and
100 m separated at the centre of a 10 km channel. (a) Depth at t = 100 s with
400 cells against the exact Riemann solution. (b) L₁ error in h at the same time
against the number of cells (100 to 3200); the fitted order is 0.997. Dotted
line: first-order convergence.

**Figure 3.** Relative deficit of the resonant peak (F = 1) with respect to the
exact linear transient solution, A_exact = 12.2827, against the number of cells
per σ. Channel with h = 160 m and open ends, Gaussian disturbance with
σ = 10 km, travel distance 400 km, C = 0.45. Minmod and monotonized-central (MC)
limiters in the linear limit (ΔP = 0.01 Pa), and minmod with ΔP = +100 Pa. Dashed
line: finite-amplitude offset at ΔP = +100 Pa, 1.60%, from the Richardson
extrapolation over the three finest of the five meshes. Grey lines: first- and
second-order convergence.

**Figure 4.** Energy budget of the closed channel at F = 1, without friction
(h = 160 m, Gaussian disturbance with σ = 20 km and ΔP = +100 Pa). (a) One- and
(b) two-dimensional channel (600 km and 600 × 200 km) at Δx = 1 km, with a travel
distance of 400 km. Left axis: energy change E − E₀ and work of the pressure
forcing W_P, divided by W_P at the final time t_f. Right axis (red): numerical
dissipation D_num = W_P − (E − E₀), as a percentage of W_P(t_f); the two zeros
coincide (horizontal line) and the right axis is magnified 33 times. E, W_P and
D_num are per unit density and, in one dimension, also per unit width. (c) D_num
as a percentage of W_P at t_f against the travel distance D, at Δx = 2 km;
the channels are D + 200 km long, except the one-dimensional one at D = 200 km,
which is 600 km long.

**Figure 5.** Response to an isotropic Gaussian disturbance (σ = 20 km,
ΔP = +100 Pa) at F = 1 in the closed 600 × 200 km channel, h = 160 m, Δx = 1 km.
(a)–(f) ζ/|ζ_IB| at six times; crosses mark the disturbance centre. (g) ζ/|ζ_IB|
along the centre line, y = 100 km, against time; the black line is the
disturbance centre. All panels share one colour scale.

**Figure 6.** Largest response reached at each point, max_t |ζ|/|ζ_IB|, for a
straight pressure front (Gaussian profile, σ = 20 km, ΔP = +100 Pa) that crosses
a 600 × 100 km channel along x at U = 10 m s⁻¹, at Δx = 1 km. (a) Uniform depth
h = h_res = U²/g = 73.96 m. (b) Depth increasing linearly across the channel, from
20 m at y = 0 to 150 m at y = 100 km. Solid line: isobath h = h_res. Dashed
lines: limits of the band |h − h_res| < 0.08 h_res. The ends of the channel are
open and its sides are reflective. Both panels share one colour scale.

**Figure 7.** Amplification against the disturbance speed U at Δx = 100 m: 20
speeds from 2 to 20 m s⁻¹, including U = c. Channel with h = 160 m and open ends,
Gaussian disturbance with σ = 10 km and ΔP = +100 Pa, travel distance 400 km,
C = 0.45, minmod limiter. The numerical maximum is taken at t = 400 km/U, over the
whole channel except the 20 km next to each end (squares) and within ±3σ of the
disturbance centre (dots). The exact solution is linear and transient, evaluated
at the same time within ±3σ. The steady factor is cut off near F = 1.

**Figure 8.** ζ/|ζ_IB| against distance and time in the one-dimensional channel
(h = 160 m, open ends, Gaussian disturbance with σ = 10 km and ΔP = +100 Pa,
travel distance 400 km, Δx = 400 m) at (a) F = 0.68 (U = 10 m s⁻¹),
(b) F = 1.00 (U = c = 14.71 m s⁻¹) and (c) F = 1.36 (U = 20 m s⁻¹). Black:
disturbance centre. Thick gold line: position of the maximum
of |ζ| within ±3σ of the centre. Thin green line: position of the global maximum.
Where the two coincide, as they do at every time in (a) and (b), the green line
runs inside a gold halo. The 20 km next to each end are excluded from both
searches. Positions are drawn only where the maximum exceeds 0.01 |ζ_IB|, which
removes only the initial state of rest. In (c) the bound response is an
elevation, because 1/(1 − F²) < 0 for F > 1, and the gold line is interrupted at
t ≈ 1.9 h, where the maximum within the window moves from the trough to the
crest. Each panel has its own colour scale.

The other files (`fig1`–`fig4`, `fig6`–`fig8` and `fig10`) are not in the revised
manuscript. `fig1`–`fig4` are the figures of `v1.0.1`, unchanged; the rest are
kept because the manuscript figures were built from them.

## Script → figure map

Every figure is written twice: `.png` at 300 dpi and `.pdf` as vector art (with
its colour maps rasterized), both with the same basename.

| Figure | Produced by | What it shows |
|---|---|---|
| `fig1_dambreak_profile` | `run_all.py::exp_dambreak` | 1D dam break at t = 100 s, numerical vs **exact** Riemann solution, nx = 400 |
| `fig2_mms_convergence` | `run_all.py::exp_mms` | Formal order of accuracy on a smooth manufactured solution, five configurations |
| `fig3_amplification_curve` | `run_all.py::exp_barrido` | Main figure of `v1.0.1`, at Δx = 400 m. Amplification vs disturbance speed, with steady linear theory. The shaded band is the reference range of 2–10 m s⁻¹; its legend says "observed", but it is a proxy (see `TO_VERIFY` above) |
| `fig4_peak_mesh_convergence` | `run_all.py::exp_barrido` | Mesh convergence of the resonant peak, with Richardson extrapolation |
| `fig5_hovmoller_1d` | `manuscript_figures.py::figura_hovmoller_1d` | Hovmöller diagrams at F = 0.68, 1.00 and 1.36, with the disturbance centre, the global maximum and the maximum within ±3σ |
| `fig6_energy_mass_2d` | `reproduce_revision.py::_figuras_canal` | Energy budget (E − E₀, work of the pressure forcing, numerical dissipation) and mass, closed 2D channel |
| `fig7_snapshots_2d` | `reproduce_revision.py::_figuras_canal` | ζ(x, y) at six times, isotropic disturbance at F = 1 |
| `fig8_hovmoller_2d` | `reproduce_revision.py::_figuras_canal` | Centre-line Hovmöller diagram of the 2D channel |
| `fig9_flat_vs_transverse_slope` | `manuscript_figures.py::figura_rampa` | Amplification envelope over uniform depth and over a transverse slope |
| `fig10_dambreak_convergence` | `reproduce_revision.py::fig_dambreak` | Dam-break L1 convergence (no new run) |
| `fig11_mms_norms` | `manuscript_figures.py::figura_mms` | Manufactured-solution errors in L1, L2 and L∞ |
| `fig12_dambreak_profile_convergence` | `manuscript_figures.py::figura_presa` | Dam-break profile and L1 convergence, side by side |
| `fig13_peak_error_vs_resolution` | `manuscript_figures.py::figura_error_pico` | Peak error against the exact linear solution, three series |
| `fig14_energy_budget_1d_2d` | `manuscript_figures.py::figura_energia` | Energy budget, 1D against 2D, from `energy_budget_series.json` |
| `fig15_snapshots_hovmoller_2d` | `manuscript_figures.py::figura_canal` | ζ(x, y) at six times and centre-line Hovmöller diagram |
| `fig16_speed_sweep_dx100` | `manuscript_figures.py::figura_barrido` | Speed sweep at Δx = 100 m against the exact transient solution |

## Validation gates reproduced by this snapshot

Every gate is a first-class test, not an optional script.

| Gate | Result |
|---|---|
| 1. Lake at rest (well-balanced), 1D and 2D | `max\|ζ\| = max\|u\| = max\|v\| = 0.0`, **exact to the bit**, on variable bathymetry; in 1D and 2D, orders 1 and 2 and the three boundary types (reflective, transmissive, periodic); in 2D also the minmod and MC limiters, mixed boundary types, anisotropic mesh and Coriolis on |
| 2. Conservation, closed domain | relative mass drift 1.6×10⁻¹⁶ (1D) and 3.3×10⁻¹⁶ (2D), with a condition of 10⁻¹²; energy never above its initial value (sampled every 20 steps) |
| 3. Dam break vs exact Riemann | L1 order **0.9970** over the nx = 100…3200 ladder, capped at ~1 by the shock, as theory requires |
| 4. 2D ↔ 1D consistency | relative difference 9.1×10⁻¹³ with the same time step; rotating the problem by 90° changes the answer by exactly 0.0 (`rotation_90`) |
| 5. Formal order (MMS, smooth) | without limiter **2.01** (1D) / **1.98** (2D); minmod (production) **1.81**; MC limiter 2.03; `order=1` negative control 0.958; L2 and L∞ in `mms_norms` |
| 6. Static inverse barometer | 1D: ζ = −0.164316 m vs −0.164350 m theoretical (**0.021 %**); 2D with the isotropic disturbance: −0.164254 m vs −0.164364 m (**0.0675 %**, `inverse_barometer_2d`) |
| 7. Resonance sweep | maximum at F = 1 within the resolution of the sweep: **11.95** at Δx = 100 m (`sweep_dx100`), against a converged value of **12.09** (Richardson extrapolation over the three finest of five meshes, `peak_exact_ladder`), a resolution bias of **1.15 %**; the exact linear value is 12.28. The values of `v1.0.1`, at Δx = 400 m and with four meshes, are unchanged in `gate5_sweep` |
| 8. Titan physical checks | all Level-C checks pass |

## Layout

```
src/                 frozen packages (constants, core, domain, forcing,
                     physics, titan_io, utils, validation)
reproduce/run_all.py one-command regeneration, fixed seed
reproduce/reproduce_revision.py   experiments added in the revision
reproduce/manuscript_figures.py   the eight figures of the manuscript
expected_outputs/    published figures (PNG + PDF), numbers.json and
                     energy_budget_series.json (+ quick/ reference)
tests/               reproduction test + the gate suite as shipped
conftest.py          import re-rooting: src/ at sys.path position 0
requirements.txt     pinned reference environment
PROVENANCE.md        provenance of every physical value
SHA256SUMS           integrity of every file above
```

### On import re-rooting

Packages live under `src/`, and every entry point inserts `src/` at **position 0**
of `sys.path` before importing anything. `from core... import ...` therefore
always resolves against this frozen copy, even when the snapshot is executed
from inside the live repository. `test_los_modulos_se_cargan_del_snapshot_no_del_codigo_vivo`
asserts this by inspecting `module.__file__`.

### Determinism

The model uses no random numbers; it is fully deterministic. A seed
(`20250101`) is fixed by protocol anyway.

- Reproduction is bit-for-bit on the same machine and NumPy build.
- Across machines the floating-point operation order may differ, so the
  reproduction test allows 1×10⁻⁹ relative.
- The exception is the quantities that must be **exactly zero** (well-balanced),
  which are checked as exact zero.

## License

MIT — see `LICENSE`. Citation metadata in `CITATION.cff`.
