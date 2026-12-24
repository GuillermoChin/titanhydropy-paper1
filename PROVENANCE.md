# PROVENANCE — Paper 1

Procedencia de **cada** dato físico usado en este snapshot. Ningún número
físico se escribe fuera de `src/constants/titan_params.py`; este documento es su
trazabilidad.

Estados: `VERIFIED` = confirmado contra fuente primaria revisada por pares, con
cita completa y DOI. `TO_VERIFY` = valor cuya fuente no está confirmada: lleva
esa etiqueta, que se escribe en la salida de toda corrida que lo usa
(`meta.to_verify` en `numbers.json`). Las constantes así etiquetadas que afectan
a los resultados son la densidad del líquido (§2) y el intervalo de referencia
de velocidades de propagación (§4); el manuscrito examina las dos en su
Sección 6.

> **Este documento no es prosa libre.** `tests/test_provenance_coherence.py`
> comprueba que el estatus que aparece aquí para cada constante es **exactamente**
> el que declara `titan_params.py`, y que ninguna entrada `VERIFIED` carece de
> DOI. Si diverge, la suite falla.

---

## 1. Constantes fundamentales de Titán

| Constante | Valor | Unidad | Estado | Fuente |
|---|---:|---|---|---|
| `g` | 1.352 | m s⁻² | `VERIFIED` | Gravedad superficial estándar (efemérides JPL); el manuscrito cita el mismo valor de Vincent et al. 2019 |
| `radius` | 2.5747×10⁶ | m | `VERIFIED` | Radio medio (efemérides JPL) |
| `rotation_period` | 15.945 d | s | `VERIFIED` | Rotación síncrona; da Ω = 4.56×10⁻⁶ s⁻¹, el valor que el manuscrito cita de Vincent et al. 2019 |
| `p_surface` | 1.467×10⁵ | Pa | `VERIFIED` | Fulchignoni et al. 2005 (ver abajo) |
| `t_surface_polar` | 90.0 | K | `TO_VERIFY` | Valor adoptado; la fuente da un rango más alto (ver abajo) |
| `rho_atm` | 5.3 | kg m⁻³ | `TO_VERIFY` | Cantidad derivada, no medida (ver abajo) |

`omega` y el parámetro de Coriolis `f = 2Ω sin(lat)` se **derivan**, no se fijan.
Vincent et al. 2019: *Ocean Dyn.* **69**, 1121–1132,
DOI 10.1007/s10236-019-01290-2.

### `p_surface` — cerrada

> Fulchignoni, M. et al., 2005. In situ measurements of the physical
> characteristics of Titan's environment. *Nature* **438**, 785–791,
> DOI 10.1038/nature04314.

HASI/Huygens midió **1467 ± 1 hPa** en superficie, es decir `1.467×10⁵ Pa`:
coincidencia **exacta** con el valor adoptado, no un redondeo. El documento base
del proyecto la redondeaba a 1.5 bar; aquí se usa el valor medido.

### `t_surface_polar` — sigue abierta, y la cita NO respalda el valor

> Jennings, D. E. et al., 2016. Surface temperatures on Titan during northern
> winter and spring. *ApJL* **816**, L17, DOI 10.3847/2041-8205/816/1/L17.

Esa fuente mide en el **polo norte** una temperatura superficial que sube de
**90.7 ± 0.5 K** a **91.5 ± 0.2 K** a lo largo de la misión. El valor del código,
**90.0 K, queda por debajo de ese rango**: es un valor **adoptado**, no medido, y
la cita no lo respalda. Se mantiene `TO_VERIFY` hasta que se adopte el valor
medido o se justifique explícitamente la diferencia.

No debe usarse el valor **ecuatorial** (93.65 ± 0.25 K, Fulchignoni et al. 2005):
de `T` dependen `rho` y `mu` del líquido.

### `rho_atm` — sigue abierta, y además es derivada

HASI **no mide** densidad: la **infiere** de `P` y `T` bajo equilibrio
hidrostático y ley de gases reales. No se ha localizado fuente primaria que
publique `5.3 kg m⁻³` con esos dígitos, y el gas ideal con la `P` y la `T` ya
verificadas da ≈ 5.2 kg m⁻³. Se mantiene `TO_VERIFY`.

**Exposición nula en el Paper 1**: `rho_atm` solo interviene en el esfuerzo de
viento, y el Paper 1 no usa forzamiento de viento. La estimación del charco de
aire frío del manuscrito (Ec. 23) tampoco usa esta constante: toma
≈ 5.2 kg m⁻³, del gas ideal con la presión y la temperatura medidas por Huygens.

## 2. Fluido criogénico

Fluido activo del Paper 1: `LIGEIA_METHANE_BASELINE`, estado **`TO_VERIFY`** en
sus tres propiedades (`rho`, `mu`, `sigma`).

| Propiedad | Valor | Unidad | Nota |
|---|---:|---|---|
| `rho` | 450.0 | kg m⁻³ | Metano líquido puro, el extremo inferior del intervalo plausible. Las demás composiciones de la Tabla 7 del manuscrito van de 535 a 662 |
| `mu` | 2.0×10⁻⁴ | Pa s | Metano puro ~92 K (TITANPOOL; Steckloff et al.) |
| `sigma` | 0.016 | N m⁻¹ | No interviene en el núcleo NLSWE (modelo de onda larga) |

Referencia rica en etano: `ETHANE_RICH_REFERENCE`
(25 % CH₄ / 70 % C₂H₆ / 5 % N₂, Lunine 1993), `rho` = 615.2 kg m⁻³ y
`mu` = 547.8 µPa s por Peng-Robinson a 94 K y 0.15 MPa. No interviene en ninguna
corrida del Paper 1: la sensibilidad a la densidad usa 450, 550 y 650 kg m⁻³ (§5).

Su `sigma` = 0.030 N m⁻¹ está **`TO_VERIFY`**: es un valor **interpolado** entre
el del metano (0.016) y el del etano (0.033), sin σ de mezcla confirmada contra
fuente primaria. El estado y el motivo van juntos a propósito: declarar el motivo
y omitir el estado deja al lector sin saber si la fuente está confirmada.

**Impacto de `rho` en los resultados:** `rho` entra únicamente a través de la
respuesta de barómetro inverso `ζ_IB = −ΔP/(ρg)`. La **amplificación A** está
normalizada por `ζ_IB` y, en el límite lineal, es **independiente de `rho`**. Con
ΔP = +100 Pa cambia un 0.68 % entre 450 y 650 kg m⁻³ (11.95, 12.00 y 12.03 a
F = 1; clave `density_sensitivity`). Las elevaciones en metros escalan con 1/ρ, y
los umbrales de presión ΔP* del manuscrito, con ρ. Por eso los resultados sobre
la resonancia valen para cualquiera de esas densidades y solo hay que reescalar
las elevaciones.

## 3. Profundidades de referencia

| Cuenca | h_max [m] | Estado | Fuente |
|---|---:|---|---|
| Ligeia Mare | 160 | `VERIFIED` | Mastrogiuseppe et al. 2014, *GRL*, DOI 10.1002/2013GL058618 |
| Moray Sinus | 85 | `VERIFIED` | Poggiali et al. 2020, *JGR: Planets*, DOI 10.1029/2020JE006558 |
| Kraken (centro) | 100 | `TO_VERIFY` | **Cota inferior, no medición** (ver abajo) |
| Punga Mare | 110 | `VERIFIED` | Mastrogiuseppe et al. 2018 (ver abajo) |

### Punga Mare — cerrada

> Mastrogiuseppe, M., Poggiali, V., Hayes, A. G., Lunine, J. I., Seu, R.,
> Di Achille, G., Lorenz, R. D., 2018. Cassini radar observation of Punga Mare
> and environs: bathymetry and composition. *Earth Planet. Sci. Lett.* **496**,
> 89–95, DOI 10.1016/j.epsl.2018.05.033.

Profundidad máxima **medida** de 110 m a lo largo de la traza de altimetría del
sobrevuelo T108.

### Kraken central — es una COTA INFERIOR, no una medida

Poggiali et al. 2020 **no detectó eco de fondo** en la cuenca central. Si el
líquido absorbe allí tanto como en Moray Sinus, la profundidad supera los 100 m:
la cota vale con esa condición, y la profundidad real sigue sin medirse. Usar
esta cifra como si fuera una medición sobreestima la certeza y, si la cota se
cumple, **subestima** la profundidad.

La Tabla 9 del manuscrito incluye además Ontario Lacus (58.2 m), que no está en
`REFERENCE_DEPTHS` ni interviene en ninguna corrida.

## 4. Velocidad de propagación — intervalo de referencia y eje del barrido

Aquí conviven dos cantidades con la misma unidad y significados **incompatibles**,
y se declaran por separado a propósito: una se toma de la literatura sobre Titán y
la otra solo define el alcance de un experimento. Mezclarlas haría imposible
distinguir «esto es lo que se conoce de Titán» de «esto es lo que decidimos
simular».

**`OBSERVED_FRONT_SPEED = (2.0, 10.0)` m s⁻¹ — INTERVALO DE REFERENCIA. Estado:
`TO_VERIFY`.** Pese al nombre de la constante, no es una observación: se adoptó
como proxy a partir de las ráfagas de tormentas ecuatoriales simuladas.

> Charnay, B. et al., 2015. Methane storms as a driver of Titan's dune
> orientation. *Nature Geoscience* **8**, 362–366, DOI 10.1038/ngeo2406.

Tres reservas, que el manuscrito declara en su Sección 6.4:

1. Charnay da el **viento de las ráfagas** (hasta 10 m s⁻¹), no la velocidad a la
   que se propaga una perturbación de presión.
2. Son tormentas **ecuatoriales**, y los mares están cerca del polo norte.
3. El intervalo **no cubre las velocidades más lentas** obtenidas para latitudes
   altas: ≈ 0.65 m s⁻¹ para una tormenta simulada a 85.8° (Rafkin et al. 2022,
   *Icarus* 373, 114755, DOI 10.1016/j.icarus.2021.114755). Las ondas de Rossby de
   Battalio y Lora 2021 (*Geophys. Res. Lett.* 48(18), e2021GL094244,
   DOI 10.1029/2021GL094244) se mueven a ≈ 2 m s⁻¹, su extremo inferior.

En los resultados solo interviene en las comprobaciones de coherencia del nivel C
(Sección 4.3 del manuscrito) y en la banda sombreada de
`fig3_amplification_curve`. Ninguna conclusión del manuscrito descansa en él.

**`SWEEP_SPEED_RANGE = (2.0, 20.0)` m s⁻¹ — DECISIÓN DE DISEÑO. Sin estado.**

No afirma nada sobre Titán: define el eje del barrido. Se elige más ancho que el
intervalo de referencia para que la curva `A(U)` quede completa a ambos lados de
`F = 1` y el máximo sea identificable en vez de caer en un extremo del eje.

**Consecuencia:** la profundidad resonante es `h_res = U²/g`, **cuadrática** en
`U`: un error de un factor 2 en la velocidad la cambia en un factor 4. El
intervalo de referencia corresponde a 3–74 m, y el barrido, a 3–296 m. Las
velocidades disponibles para las latitudes de los mares, 0.65–2 m s⁻¹, la llevan
a 0.3–3 m: a los **márgenes someros** de las cuencas y no a sus centros
profundos. A esas profundidades no se aplican las amplificaciones calculadas
aquí (Sección 6.5 del manuscrito). La velocidad de propagación de las
perturbaciones de presión en latitudes altas no se ha medido.

## 5. Parámetros que NO son datos físicos

Estos se **barren**, no se citan. Viven en `src/forcing/`, no en
`titan_params.py`, precisamente porque no existe medida para Titán: un parámetro
sin fuente no puede convivir con las constantes que sí la tienen, o el lector no
sabría cuáles descansan en una medida y cuáles en una elección.

| Parámetro | Valor usado | Dónde |
|---|---:|---|
| Fricción lineal `r` | 2×10⁻⁴ s⁻¹ | En los tests de barómetro inverso, para amortiguar el seiche. En el equilibrio `u = 0`, así que **no sesga** el valor de equilibrio |
| Fricción lineal `r` | 1×10⁻⁵ s⁻¹ | En el escenario resonante del nivel C (Apéndice C.3 del manuscrito) |
| Manning `n` | 0.025 y 0.050 s m⁻¹ᐟ³ | Solo en la sensibilidad a la fricción de la revisión (ver §5 bis) |
| Arrastre de viento `C_d` | 1.5×10⁻³ | No usado en Paper 1 (sin forzamiento de viento) |
| Densidades de la sensibilidad a ρ (`DENSITY_SENSITIVITY_RANGE`) | 450, 550, 650 kg m⁻³ | Solo en la sensibilidad a la densidad de la revisión. Decisión de diseño, como `SWEEP_SPEED_RANGE`; vive en `titan_params.py` |

Igualmente son decisiones, no datos: ΔP = +100 Pa, el número de Courant
(C = 0.45; 0.40 en la pendiente transversal; 0.30 y 0.20 en las sensibilidades),
σ (10 km en el canal abierto; 20 km en los canales cerrados y en la pendiente),
la longitud del recorrido, las resoluciones de malla y las tolerancias de los
tests. La configuración de cada caso está en la Tabla 2 y el Apéndice C del
manuscrito, y en el docstring del test o del experimento correspondiente.

### 5 bis. Excepción: los dos valores de Manning de la sensibilidad a la fricción

Por decisión del autor (18 de noviembre del 2026), los dos coeficientes de
Manning de la sensibilidad a la fricción viven en `titan_params.py`. Están
marcados como `TO_VERIFY` y etiquetados como **parámetro libre, no dato de
Titán**, para que toda cantidad que dependa de ellos lleve la etiqueta. No
existe ningún valor medido para Titán. Solo intervienen en la sensibilidad a la
fricción (Sección 5.6 del manuscrito).

| Parámetro | Valor | Estatus | Fuente |
|---|---:|---|---|
| `N_MANNING_BAJO` | 0.025 s m⁻¹ᐟ³ | `TO_VERIFY` | Valor estándar de modelación de tsunamis terrestres: Bricker et al. 2015, *Coast. Eng. J.* 57(2), 1550005, doi:10.1142/S0578563415500059; Cárdenas y Catalán 2022, *GeoHazards* 3(4), 492–507, doi:10.3390/geohazards3040025 |
| `N_MANNING_ALTO` | 0.050 s m⁻¹ᐟ³ | `TO_VERIFY` | 2× el estándar: cota deliberadamente generosa (prueba de estrés). **Sin fuente** |

## 6. Datos observacionales redistribuidos

**Ninguno.** El Paper 1 trabaja exclusivamente sobre **geometría idealizada**
(canales y cuencas rectangulares). Los únicos números externos usados son
escalares publicados (profundidades máximas, velocidades de tormentas simuladas,
gravedad), citados arriba. No se redistribuye ningún producto de datos de PDS ni
de ninguna otra misión. La aplicación a batimetría medida queda para un estudio
posterior (Sección 7.3 del manuscrito).

## 7. Auditoría automática

`src/constants/titan_params.py::audit_provenance()` devuelve la lista viva de
constantes en `TO_VERIFY`, **iterando** sobre `TITAN_PROVENANCE` y
`REFERENCE_DEPTHS` en vez de llevarla escrita a mano. Está embebida en
`expected_outputs/numbers.json` bajo `meta.to_verify`, y un test falla si
desaparece.

Estado al congelar este snapshot: **8 entradas pendientes**.

1. `TITAN.t_surface_polar`
2. `TITAN.rho_atm`
3. `LIGEIA_METHANE_BASELINE` (`rho`/`mu`/`sigma`)
4. `ETHANE_RICH_REFERENCE` (`sigma`)
5. `REFERENCE_DEPTHS['kraken_central_min']`
6. `OBSERVED_FRONT_SPEED`
7. `N_MANNING_BAJO` (parámetro libre; §5 bis)
8. `N_MANNING_ALTO` (parámetro libre; §5 bis)

Las entradas 7 y 8 no son datos que haya que verificar contra una medida de
Titán, que no existe: son las dos elecciones de la sensibilidad a la fricción, y solo
afectan a esa sensibilidad. De las seis primeras, **las que afectan a los
resultados son la densidad del líquido (entrada 3) y el intervalo de referencia
de velocidades (entrada 6)**, y el manuscrito examina las dos en su Sección 6. La
densidad fija la escala de las elevaciones (§2). El intervalo de velocidades
interviene en las comprobaciones de coherencia del nivel C (§4), igual que la
cota inferior de Kraken (entrada 5). `t_surface_polar`, `rho_atm`, la viscosidad
y la tensión superficial no intervienen en ninguna corrida del Paper 1.

## 8. Garantía de coherencia

El estatus de verificación de cada constante es **un solo dato**, no una
afirmación repetida en varios sitios. Vive en `TITAN_PROVENANCE` y
`REFERENCE_DEPTHS` dentro de `src/constants/titan_params.py`;
`audit_provenance()` **itera** sobre ellos en vez de llevar una lista escrita a
mano, y la lista resultante viaja embebida en `expected_outputs/numbers.json`
bajo `meta.to_verify`.

`tests/test_provenance_coherence.py` comprueba que este documento declara para
cada constante **exactamente** el estatus que declara el código, que ninguna
entrada `VERIFIED` carece de cita con DOI, y que el recuento de pendientes de la
§7 es el real. Si alguno de los tres se aparta, la suite falla.

Un documento de procedencia que pueda contradecir al código que describe no
documenta nada: por eso la coherencia se comprueba, no se confía.
