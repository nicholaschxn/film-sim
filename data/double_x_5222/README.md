# EASTMAN DOUBLE-X Negative Film 5222 / 7222: datasheet data

**Source:** KODAK Publication H-1-5222, *EASTMAN DOUBLE-X Negative Film 5222 / 7222,
Technical Data*, March 2022 (revised 3-22). Kodak publishes the PDF on its website; it
isn't redistributed here. Download it to `datasheets/DOUBLEX-Technical-Data-EN.pdf` to
regenerate these files.

The datasheet gives curves only as raster graphs (~740 px wide), with no tables of
numbers. Every CSV here was traced from those graphs by
[`scripts/digitize_5222.py`](../../scripts/digitize_5222.py). Each file's `#` header
records the graph, page, conditions, axis calibration, and precision. Run
[`scripts/check_overlay_5222.py`](../../scripts/check_overlay_5222.py) to plot every
CSV back over its original graph (output goes to `out/step1/`, which is gitignored
because it contains Kodak's graphics).

## Files

| File | Graph (page) | Contents |
|---|---|---|
| `characteristic_curves.csv` | Sensitometric Curves (p.3) | Density vs. log10 lux-s for 5 development times, −2.99 to −0.40, step 0.02 log E |
| `mtf.csv` | Modulation-Transfer Function Curves (p.2) | Response (%) vs. cycles/mm, 2.5–100 c/mm |
| `spectral_sensitivity.csv` | Spectral Sensitivity Curves (p.3) | log10(1 / erg·cm⁻²) vs. nm at D = 0.3 and 1.0 above gross fog, every 2 nm |
| `inset_gamma_fog_vs_time.csv` | Time-Gamma / Time-Fog inset (p.3) | Gamma and net fog vs. development time. **Low precision** |
| `datasheet_values.csv` | Text and tables (pp.1–2) | Granularity, resolving power, EI, processing values |

## Processing conditions

The fits are valid only for these conditions (ground rule 5).

**Recommended process (p.2):** KODAK Developer **D-96** at **21 ± 0.3 °C** (70 ± ½ °F),
approx. **7 min**, developed to a **control gamma of 0.65–0.70** (Status M blue). The
process runs in a continuous-immersion machine with spray-jet recirculation agitation:
stop rinse 50 s → KODAK Fixer F-5 11 min → counter-current wash 10 min (all 21 ± 1 °C) →
dry at 35 °C. Replenishment for 35 mm is 1250 mL D-96R per 100 ft.

The graphs were not all measured under the same conditions:

| Data | Exposure | Development | Densitometry |
|---|---|---|---|
| Characteristic curves | Daylight, 1/50 s, intensity-scale sensitometer | D-96, 21 °C, **4, 5, 6½, 9, 12 min** | **Status M (Blue)** |
| Time-gamma / time-fog inset | (same graph) | D-96, 21 °C, 4–12 min | Status M (Blue), assumed |
| Spectral sensitivity | **1.4 s** | D-96, 21 °C, to recommended control gamma | Diffuse visual |
| MTF | Tungsten | D-96, 21 °C, recommended control gamma | Diffuse visual |
| Granularity (14), resolving power | Tungsten | D-96, 21 °C, recommended control gamma | Diffuse visual |

### The five characteristic curves

| Dev. time (min) | Kodak's printed gamma | Max slope of the digitized curve over any 1.0 log E window |
|---|---|---|
| 4 | 0.50 | 0.513 |
| 5 | 0.56 | 0.574 |
| 6½ | 0.66 | 0.672 |
| 9 | 0.84 | 0.813 |
| 12 | 1.05 | 1.053 |

The **6½ min (γ 0.66)** curve is the one inside the recommended 0.65–0.70 control gamma,
so it corresponds to the image-structure data (MTF, granularity) and to the EI 200/250.
All five are digitized for push/pull fitting. The 9 min curve's traced slope is 0.03
below its label even though the trace sits on the printed line (see overlay). The gap
is most likely in how Kodak drew or labelled it, not a digitizing error.

## Notes and caveats

- **Log exposure axis:** the graph uses bar notation (3̄.0 = −3.0). Values here are
  plain signed log10(lux-seconds), from −3.0 to about −0.4.
- **Density includes base + fog.** At the left edge of the graph (log E −2.99) the
  curves read 0.215 / 0.220 / 0.220 / 0.257 / 0.284 for 4 / 5 / 6½ / 9 / 12 min,
  Status M blue. This includes the grey acetate base. The curves are still rising
  slightly here, so true base + fog is a little lower.
- **Toe merging:** below about log E −2.5 the 4, 5 and 6½ min curves overlap into one
  printed band (and 9/12 min below about −2.9). The digitizer traces all five curves
  together, keeps them in order, and splits merged bands by the single-line width.
  Inside a merged band each curve is uncertain by about ±1 px (±0.007 D).
- **Loading:** use `filmsim.datasheet.load_csv()`. `np.genfromtxt(names=True)` takes
  its column names from the first `#` line and misreads these files.
- **Precision:** 1 px ≈ 0.007 D / 0.007 log E (characteristic curves). Axis calibration
  residuals are ≤ 0.4 px; see each CSV's header.
- **Spectral sensitivity units** are erg/cm², not lux-s. They need converting (through
  the photopic luminous efficiency) before they can be combined with the characteristic
  curves. Near the red cut-off (~630–670 nm) the curves are steep, so 1 px in x
  corresponds to about 0.1 in log sensitivity.
- **MTF** starts at 114% at 2.5 c/mm and peaks at about 125% near 4 c/mm (adjacency
  effects in development, which a pure light-scattering kernel can't produce). It
  falls through 100% near 17 c/mm and ends at 15.6% at 100 c/mm, the graph's last
  plotted point.
- **Spectral sensitivity** is traced over 400.6–670 nm (D = 0.3) and 420–660 nm
  (D = 1.0), the extent of the printed curves.
- **CSV grids:** each curve is resampled on a regular grid, and the traced first and
  last points are kept as extra rows, so the end steps can be shorter than the rest.
- **Inset fog axis** is labelled only "10" and "20" with no units. Values are stored in
  those raw axis units; density × 100 is the likely reading (so 20 = 0.20). The inset is
  about 150 × 120 px, so use it for trends only.
- **Granularity** follows Kodak's convention: rms granularity = 1000 × σ(D), measured
  with a 48 µm circular aperture at net diffuse density 1.0.
