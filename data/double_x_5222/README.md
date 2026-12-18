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

## Tone model fit (Step 2)

[`tone_fit.json`](tone_fit.json) holds the analytic grain model
([`filmsim/model.py`](../../filmsim/model.py)) fitted jointly to all five
characteristic curves by [`scripts/fit_tone_5222.py`](../../scripts/fit_tone_5222.py).
Plot: [`docs/images/tone_fit_5222.png`](../../docs/images/tone_fit_5222.png).

| Dev. time | Max \|error\| (D) | RMS (D) | Gamma: datasheet (digitized) | Gamma: model |
|---|---|---|---|---|
| 4 min | 0.011 | 0.006 | 0.513 | 0.501 |
| 5 min | 0.015 | 0.007 | 0.574 | 0.560 |
| 6½ min | 0.011 | 0.006 | 0.672 | 0.664 |
| 9 min | 0.016 | 0.007 | 0.813 | 0.808 |
| 12 min | 0.008 | 0.004 | 1.053 | 1.052 |

The target was ≤ 0.05 D everywhere. Digitizing precision is about 0.007 D, so the
residuals are near that floor.

**Model:** two blended crystal populations, fast/large and slow/small. Each has
log-normal crystal radii, Poisson photon absorption, and a log-normal per-grain photon
threshold. Developed grains are opaque discs, and mean density follows the
Boolean-model coverage formula. Shared across development times: crystal densities
(0.45 and 8.3 per µm²) and threshold spreads (ln-sd 0.52 and 1.85). Per development
time: the median threshold of each population, the developed-grain size, and base + fog.

| Dev. time | Median threshold, fast / slow (photons) | Developed radius ÷ crystal radius | Base + fog |
|---|---|---|---|
| 4 min | 25.6 / 93.1 | 1.13 | 0.198 |
| 5 min | 23.3 / 79.9 | 1.19 | 0.200 |
| 6½ min | 20.1 / 75.2 | 1.30 (fixed) | 0.203 |
| 9 min | 17.7 / 45.1 | 1.39 | 0.212 |
| 12 min | 19.9 / 51.8 | 1.59 | 0.230 |

**Held fixed:** mean density alone cannot determine these, so they are fixed priors
until Step 7.
- Crystal sizes (median radius 0.50 / 0.25 µm, ln-sd 0.30).
- Quantum efficiency 0.3. Left free, it runs to its bound of 1 with no change in fit,
  because only its ratio to the threshold matters.
- Developed radius ratio 1.3 at 6½ min. Only crystal density × ratio² is identifiable.
- Base + fog is one shared base density (fitted: 0.189) plus the inset's net fog at
  each time. Left free per curve, base + fog *fell* with development time, which is
  unphysical.

**Alternatives tried:**

| Model | Free params | Worst error (D) | Why not chosen |
|---|---|---|---|
| 1 population, per-time thresholds | 13 | 0.041 | Threshold spread ln-sd 3.9 (≈3 decades); base + fog 0.12, well below where the curves flatten |
| 1 population, power law in time | 7 | 0.067 (9 min) | Fails target |
| 2 populations, power law in time | 9 | 0.049 (9 min) | Only just passes; would allow arbitrary push/pull times |
| **2 populations, per-time thresholds** | **19** | **0.016** | **Chosen** |

**Findings:**
- **The 9 min curve is out of family.** Any model where threshold and grain size
  change smoothly with time misses it by about 0.05–0.07 D. With free per-time values,
  its fitted thresholds fall *below* the 12 min ones. This matches Step 1, where its
  digitized gamma (0.81) was below Kodak's label (0.84). It is most likely a drafting
  inconsistency in the datasheet.
- **The model only holds inside the datasheet's range.** At 6½ min, the
  every-grain-developed ceiling is D ≈ 1.95, only 0.3 above the last datasheet point
  (log E −0.4). So the model predicts a shoulder starting just past the data. The
  datasheet says nothing about exposures above log E −0.4, about 3.5 stops above a
  meter-indicated mid-grey at EI 250. Decision (Step 6): the extrapolated shoulder is
  kept as an explicit assumption, not tuned. `develop.py` reports how many pixels of a
  photo fall above log E −0.4.
