# KODAK VISION3 250D Color Negative Film 5207 / 7207: datasheet data

**Source:** KODAK Publication H-1-5207, *KODAK VISION3 250D Color Negative Film 5207 /
7207*, March 2022 (revised 3-22): the edition with the rem-jet backing. Kodak publishes
the PDF on its website
(<https://www.kodak.com/content/products-brochures/Film/VISION3-250D-Technical-Data-EN.pdf>),
but it isn't redistributed here. To regenerate these files, download it to
`datasheets/VISION3-250D-Technical-Data-EN.pdf`.

The sheet uses the same template as 5219's (`data/vision3_5219/`), with different
drawings. Every CSV here was traced from its raster graphs (about 590–750 px wide) by
[`scripts/digitize_5207.py`](../../scripts/digitize_5207.py), using the shared tools in
[`scripts/digitize_common.py`](../../scripts/digitize_common.py). Each file's `#` header
records the graph, page, conditions, axis calibration, how crossings and overlaps were
resolved, and the precision.

To check the traces, [`scripts/check_overlay_colour.py`](../../scripts/check_overlay_colour.py)
`5207` plots each CSV back over its graph, with zoomed panels on the hard parts. It writes
to `out/250d/5207/`, which is gitignored because it contains Kodak's graphics. Load the
files with `filmsim.datasheet.load_csv()`.

## Files

| File | Graph (page) | Contents |
|---|---|---|
| `characteristic_curves.csv` | Sensitometric Curves (p.3) | R/G/B density vs. log10 lux-s, −3.68 to +1.08, step 0.02 log E |
| `rms_granularity.csv` | Diffuse rms Granularity Curves (p.3) | R/G/B density and σ_D vs. log *relative* exposure, 0–5 |
| `mtf.csv` | Modulation-Transfer Function Curves (p.3) | R/G/B response (%) vs. cycles/mm, 2.5–78 c/mm |
| `spectral_sensitivity.csv` | Spectral Sensitivity Curves (p.4) | log10(1 / erg·cm⁻²) for each layer vs. nm, every 2 nm |
| `spectral_dye_density.csv` | Spectral Dye Density Curves (p.4) | Y/M/C dyes (peak 1.0), midscale neutral and D-min vs. nm, 400–800 nm |
| `datasheet_values.csv` | Text and tables (pp.1–3) | EI by light source, reciprocity, process, base, exposure times, aperture, LAD |

## Conditions

All data are for **Process ECN-2** (KODAK Publication H-24.07).

| Data | Exposure | Densitometry |
|---|---|---|
| Characteristic curves | **5500 K daylight**, 1/50 s | Status M |
| Spectral sensitivity | effective **0.02 s**; D = 0.2 above D-min | Status M |
| MTF | 5500 K daylight | Status M |
| Granularity | not stated; 48 µm aperture (p.3 text) | diffuse rms, "modified measuring techniques" |
| Spectral dye density | — | single dyes peak-normalized and net of D-min; midscale neutral and D-min are total densities (below) |

The characteristic curves were measured with daylight, so 5207's **reference light is
5500 K** (5219's is 3200 K). Layer exposures for 5207 are in 5500 K-equivalent lux-s
(`filmsim.layers`), and the curves are read at them directly.

**Speed (pp.1–2):** EI 250 in daylight (also metal halide, HMI) with no filter. Under
3000–3200 K tungsten it is EI 64 behind a WRATTEN 2 80A (`data/filters/`). The 80A's
nominal factor is 2 stops, which suggests the film is about as fast under filtered
tungsten as in daylight. The spectral sensitivities predict EI 68 for 3200 K + 80A
(`layers.predicted_ei`), +0.08 stop from Kodak's 64. Warm-white fluorescent: EI 125 with
CC20M + CC05R; cool-white: EI 100 with CC40B.

**Base:** acetate with a rem-jet backing, as on 5219.

**Reciprocity:** no correction from 1/1000 s to 1 s.

## Summary of the digitized curves

| Layer | D-min | D-max on graph | Max slope (1.0 log E window) | log E at D-min + 1.0 |
|---|---|---|---|---|
| R | 0.18 | 1.84 | 0.48 | −0.70 |
| G | 0.58 | 2.55 | 0.56 | −0.99 |
| B | 0.84 | 2.73 | 0.55 | −0.92 |

Densities include the base and the orange coloured-coupler mask. The curves are still
rising at the right edge of the graph (log E +1.08).

Spectral sensitivity peaks are at 468 nm (yellow-forming, log S 2.48), 548 nm
(magenta-forming, 2.40) and 652 nm (cyan-forming, 2.38): much flatter across the three
layers than 5219's (3.20 / 2.79 / 2.46), as a daylight balance needs. Dye peaks are at
446 nm (yellow), 538 nm (magenta) and 684 nm (cyan). The MTF puts the red layer last
(B and G meet at ~80 c/mm, R is about half their response there), the reverse of 5219.

## Notes and caveats

- **Log exposure axis:** ticks every 0.6 log E (2 camera stops), drawn inside the frame;
  the axis is a least-squares fit through nine ticks (residual < 0.6 px).
- **Granularity x axis is relative.** `fit_colour.grain_offset` ties it to lux-s by
  matching the graph's own density curves to the characteristic curves: log E =
  rel − 3.645.
- **Granularity grain curves are dashed.** Dashes were separated from the solid density
  lines by component size and closed along x. Left of 1.7 log rel. E the G and R grain
  curves run 3–7 px apart; there each dash is one point (its centroid), assigned to the
  upper (G) or lower (R) line. Left of 0.8, the B grain dashes ride on the B density line;
  there σ_D is the mean row of the ink beyond the line's two rows, and the density curve
  is the line's centre from the columns where no dash touches it.
- **MTF:** gridlines are repainted from their neighbours before tracing. Below about
  20 c/mm the three curves run within ~2 px of each other near 100% and are told apart
  by continuity only. R's last 40 px are traced separately (the family tracer loses it at
  the 50 c/mm gridline).
- **Spectral sensitivity:** the layer labels are removed as small components once the
  gridlines are gone. Yellow × magenta (~495 nm) and magenta × cyan (~590 nm) cross in X
  shapes whose lines merge over ~20 rows; each flank is traced on both sides and the
  crossing interpolated. Cyan's short-wave tail below log S 0.05 (530–545 nm, on the
  frame line) is not traced; it is under 1/2000 of the peak.
- **Spectral dye density:** each solid curve is traced alone through the crossings.
  Cyan and the midscale neutral touch at 735–765 nm and part again without crossing (the
  upper line stays upper), so cyan keeps the upper branch; the touch is interpolated.
  D-min is dashed: it is the column-wise centre of its isolated dashes, interpolated
  where a dash merges into a solid curve.
- **Midscale neutral includes D-min**, as on 5219 (despite the graph's "D-mins
  subtracted" note, which applies to the single dyes): it equals 1.014 × D-min +
  0.64 yellow + 0.61 magenta + 0.57 cyan within 0.009 D RMS (as a net density the best
  three-dye fit is 0.060 D RMS). Its Status M densities (B 1.503, G 1.200, R 0.755) lie
  on the three characteristic curves at log E −1.56, −1.67 and −1.59 (−1.61 ± 0.05).
- **D-min spectrum vs. the curves:** the dashed D-min's Status M is 0.849 / 0.551 / 0.211
  (B/G/R); the curves start at 0.844 / 0.577 / 0.175. Green is short by 0.026 (fog dye
  makes it up, as on 5219), but red is **0.036 too high**, which fog cannot remove (fog
  dye is ≥ 0). The tone fit's red toe carries that offset (inside the 0.05 D target). It
  may be the dashed curve's drawing (2–3 px over 600–700 nm) or the two graphs' different
  equipment; the printer timing absorbs a D-min offset.
- **Units:** spectral sensitivity is in erg/cm², not lux-s; `filmsim.layers` converts it.
