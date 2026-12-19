# KODAK VISION3 500T Color Negative Film 5219 / 7219: datasheet data

**Source:** KODAK Publication H-1-5219, *KODAK VISION3 500T Color Negative Film 5219 /
7219*, March 2022 (revised 3-22): the edition with the rem-jet backing. Kodak publishes
the PDF on its website, but it isn't redistributed here. To regenerate these files,
download it to `datasheets/VISION3_5219_7219_Technical-data.pdf`.

The datasheet's curves exist only as raster graphs (about 590–780 px wide). Every CSV
here was traced from them by [`scripts/digitize_5219.py`](../../scripts/digitize_5219.py),
using the shared tools in [`scripts/digitize_common.py`](../../scripts/digitize_common.py).
Each file's `#` header records the graph, page, conditions, axis calibration, how
crossings and overlaps were resolved, and the precision.

To check the traces, [`scripts/check_overlay_colour.py`](../../scripts/check_overlay_colour.py)
plots each CSV back over its graph, with zoomed panels on the hard parts. It writes to
`out/step9/5219/`, which is gitignored because it contains Kodak's graphics. Load the
files with `filmsim.datasheet.load_csv()`.

## Files

| File | Graph (page) | Contents |
|---|---|---|
| `characteristic_curves.csv` | Sensitometric Curves (p.3) | R/G/B density vs. log10 lux-s, −3.95 to +0.98, step 0.02 log E |
| `rms_granularity.csv` | Diffuse rms Granularity Curves (p.3) | R/G/B density and σ_D vs. log *relative* exposure, 0–5 |
| `mtf.csv` | Modulation-Transfer Function Curves (p.3) | R/G/B response (%) vs. cycles/mm, 2.5–80 c/mm |
| `spectral_sensitivity.csv` | Spectral Sensitivity Curves (p.4) | log10(1 / erg·cm⁻²) for each layer vs. nm, every 2 nm |
| `spectral_dye_density.csv` | Spectral Dye Density Curves (p.4) | Y/M/C dyes (peak 1.0), midscale neutral and D-min vs. nm, 400–800 nm |
| `datasheet_values.csv` | Text and tables (pp.1–3) | EI by light source, reciprocity, process, base, exposure times, aperture, LAD |

Fitted from these data:

- [`stock_fit.json`](stock_fit.json): the colour stock (grain, dye-cloud and fog
  parameters of all three layers), fitted jointly to the characteristic curves and the
  granularity curves (Steps 11–12, `scripts/fit_stock_colour.py`). It also records the
  granularity-axis offset and the midscale-neutral and D-min checks. Plot:
  [`docs/images/step12_colour_stock.png`](../../docs/images/step12_colour_stock.png).
- [`mtf_fit.json`](mtf_fit.json): per-layer light scattering and adjacency, fitted to
  `mtf.csv` (Step 12, `scripts/mtf_colour.py`).

The granularity graph's x axis is relative. `fit_colour.grain_offset` ties it to lux-s
by matching the graph's own density curves to the characteristic curves: one offset for
all three channels, log E = rel − 3.84 (per channel B −3.76, G and R −3.88).

## Conditions

All data are for **Process ECN-2** (KODAK Publication H-24.07). The graphs were not all
measured the same way:

| Data | Exposure | Densitometry |
|---|---|---|
| Characteristic curves | 3200 K tungsten, **1/50 s** | Status M ("ECN-2" densitometry) |
| Spectral sensitivity | effective **1/25 s**; D = 0.2 above D-min | Status M |
| MTF | 3200 K tungsten | Status M |
| Granularity | not stated; 48 µm aperture (p.3 text) | diffuse rms, "modified measuring techniques" |
| Spectral dye density | — | single dyes peak-normalized and net of D-min; midscale neutral and D-min are total densities |

**Speed (p.1–2):** EI 500 under 3200 K tungsten with no filter. In daylight it is EI 320
with a WRATTEN 2 No. 85 filter. The No. 85 costs ⅔ stop, which suggests the film is
about as fast in daylight as in tungsten. Step 10 checks this against the spectral
sensitivity curves. The colour balance is 3200 K ± 200 K.

**Base:** acetate with a rem-jet backing. Rem-jet suppresses halation, which matters
for Step 13.

## Summary of the digitized curves

| Layer | D-min | D-max on graph | Max slope (1.0 log E window) | log E at D-min + 1.0 |
|---|---|---|---|---|
| R | 0.19 | 1.86 | 0.46 | −0.86 |
| G | 0.58 | 2.56 | 0.54 | −1.17 |
| B | 0.84 | 2.74 | 0.53 | −1.10 |

Densities include the base and the orange coloured-coupler mask (D-min is not
subtracted). The curves are still rising at the right edge of the graph (log E +1.0).

Spectral sensitivity peaks are at 404 nm (yellow-forming, log S 3.20), 550 nm
(magenta-forming, 2.79) and 652 nm (cyan-forming, 2.46). Dye peaks are at 446 nm
(yellow), 540 nm (magenta) and 680 nm (cyan).

## Notes and caveats

- **Log exposure axis (characteristic curves):** the top-axis ticks are drawn unevenly,
  while the camera-stop ticks under the graph are even. The axis is therefore a
  least-squares fit, residual 5.8 px (≤ 0.05 log E).
- **Granularity x axis is relative.** Its zero is arbitrary. It can be tied to lux-s by
  matching its density curves to the characteristic curves (the same layers and
  process), which is a later step's job, not the digitizer's.
- **Granularity grain curves are dotted.** The dots were separated from the solid
  density lines by component size and joined. From about 0.95 to 1.45 log rel. E, Kodak
  drew the green-grain dots along the upper edge of the blue density line. There, σ_D
  is that ink edge + 1 px. The grain curves stop at 4.88, where R and G converge at the
  right axis.
- **MTF:** gridlines are repainted from their neighbours before tracing. R and G share
  one band below about 20 c/mm. The rise above 100% is Kodak's (adjacency effects).
- **Spectral sensitivity:** the steep flanks are traced row by row through their
  crossings. Magenta's long-wave flank crosses cyan's at a shallow angle near 594 nm
  and is interpolated over about 3 nm there. Yellow's tip at about 528 nm ends on top
  of cyan's small hump, so cyan's hump top (510–548 nm) is interpolated. On the flanks,
  1 px in x is up to 0.04 in log sensitivity.
- **Spectral dye density:** each curve is traced alone through the crossings. Left of
  the magenta/cyan crossing at about 455 nm, the assignment follows slope continuity:
  magenta dips slightly below zero at about 445 nm, consistent with its coloured
  coupler being consumed. The midscale neutral overlaps cyan at 640–660 nm and touches
  it again at 740–760 nm. At the second touch, cyan keeps the upper branch, because
  beyond 700 nm only cyan dye absorbs, so the neutral should follow 0.75 × cyan plus the
  small D-min there. Both overlaps are interpolated. D-min starts at 403 nm, where the
  axis ticks touch it.
- **Midscale neutral includes D-min** (found in Step 11; Kodak's note only says the
  single dyes are peak-normalized). It equals 0.975 × D-min + 0.80 yellow + 0.72 magenta
  + 0.75 cyan within 0.013 D RMS. Its Status M densities (B 1.575, G 1.337, R 0.851)
  lie on the three characteristic curves at the same exposure, log E −1.61 ± 0.02. That
  makes it the total density of a grey exposed there, and it checks this digitization
  against the characteristic curves.
- **Units:** spectral sensitivity is in erg/cm², not lux-s. Step 10 converts it.
