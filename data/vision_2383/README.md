# KODAK VISION Color Print Film 2383 / 3383: datasheet data

**Source:** KODAK Publication H-1-2383, *KODAK VISION Color Print Film 2383 / 3383*,
March 2022 (revised 3-22). Kodak publishes the PDF on its website, but it isn't
redistributed here. To regenerate these files, download it to
`datasheets/KODAK-VISION-Color-Print-Film-2383-3383-data-sheet.pdf`.

The datasheet's curves exist only as small raster graphs (about 400–525 px wide, roughly
half the resolution of the 5219 sheet). Every CSV here was traced from them by
[`scripts/digitize_2383.py`](../../scripts/digitize_2383.py), using the shared tools in
[`scripts/digitize_common.py`](../../scripts/digitize_common.py). Each file's `#` header
records the graph, page, conditions, axis calibration, how crossings and overlaps were
resolved, and the precision.

To check the traces, [`scripts/check_overlay_colour.py`](../../scripts/check_overlay_colour.py)
plots each CSV back over its graph. It writes to `out/step9/2383/`, which is gitignored.
Load the files with `filmsim.datasheet.load_csv()`.

## Files

| File | Graph (page) | Contents |
|---|---|---|
| `characteristic_curves.csv` | Sensitometric Curves (p.4) | R/G/B density vs. log10 lux-s, from each curve's start to +2.59, step 0.02 log E |
| `rms_granularity.csv` | Diffuse rms Granularity Curves (p.4) | R/G/B density and σ_D vs. log10 lux-s, 0–1.95 |
| `mtf.csv` | Modulation-Transfer Function Curves (p.4) | R/G/B response (%) vs. cycles/mm, 2.5–80 c/mm |
| `spectral_sensitivity.csv` | Spectral Sensitivity Curves (p.5) | log10(1 / erg·cm⁻²) for each layer at D = 1.0, plus two unlabelled short-wave tails |
| `spectral_dye_density.csv` | Spectral Dye Density Curves (p.5) | Y/M/C dyes and visual neutral vs. nm, 350–748 nm |
| `datasheet_values.csv` | Text (pp.1–5) | Process, base, layer order, printer filter, reciprocity, exposure times, normalizations |

## Conditions

**Process:** the text says to process in **ECP-2E**. The graphs are labelled **ECP-2D**
(and "CP-2D" on the dye graph), so the curves predate the current process. This
project treats the curves as valid for ECP-2E and records the mismatch here.

| Data | Exposure | Densitometry |
|---|---|---|
| Characteristic curves | **1/500 s** tungsten + KODAK Heat Absorbing Glass No. 2043 (+ Series 1700 filter) | **Status A** |
| Spectral sensitivity | tungsten **1/50 s**; D = 1.0 | (Status A, assumed) |
| MTF | tungsten 3200 K, 35% modulation target | Status A |
| Granularity | not stated; aperture not stated | Status A, "modified measuring techniques" |
| Spectral dye density | — | dyes normalized to a visual neutral of 1.0 under a xenon-arc illuminant |

Status A is the densitometry for print materials viewed by projection, and Status M is
for negatives. Step 14 has to bridge the two: the negative's Status M densities don't
directly give the print's exposure.

**Printing:** the overall filtration should include a WRATTEN 2 No. 2B UV filter.
Exposures from 1/10 s to nearly 1/3000 s print with little change in tone scale.

**Base and layers:** 120 µm ESTAR polyester with no rem-jet; instead there is an
antihalation layer of solid-particle dyes under the emulsion. From the support up, the
layers are blue-sensitive/yellow, red/cyan, green/magenta.

## Summary of the digitized curves

| Layer | D-min | D-max | Max slope (1.0 log E window) | log E at D-min + 1.0 |
|---|---|---|---|---|
| R | 0.05 | 4.12 | 3.34 | 1.02 |
| G | 0.05 | 4.12 | 3.16 | 0.68 |
| B | 0.11 | 4.12 | 3.25 | 0.40 |

D-min is the density where each curve starts on the graph. The curves start at
different exposures: B at log E −0.98, G at −0.69, R at −0.39. All three run into a
shared plateau at D ≈ 4.12.

Spectral sensitivity peaks are at 468 nm (yellow-forming, log S +0.63), 552 nm
(magenta-forming, −0.31) and 694 nm (cyan-forming, −1.08). The print film is far more
sensitive to blue than to red, as print stocks are, to balance the orange mask of the
negative. Dye peaks are at 446 nm (yellow, 0.81), 542 nm (magenta, 0.88) and 658 nm
(cyan, 1.09).

## Notes and caveats

- **Small graphs:** 1 px is 0.016 log E and 0.016 D on the characteristic curves,
  1.5 nm on the spectral graphs, and about 1.7% on the MTF.
- **Characteristic curves:** the G and R toes are drawn 2–4 px above the frame line and
  overlap each other. The log E 0 tick touches them and is interpolated across. The
  three curves share the plateau, where they are split by line width.
- **Granularity density curves:** the three curves are separate in the toe. On the steep
  part they lie within 1–3 px (0.013–0.04 D) of each other, in two bands:
  - B is the left band and R the right one;
  - G is merged with B below D ≈ 2.4 and with R above it, judged by which run is wider.

  The near-vertical top ends (above D ≈ 3.1) are averaged within a pixel column, so
  they read up to 0.1 D low.
- **Granularity grain curves:** R and G run 2–3 px apart with a grey pixel between them,
  so they were traced on a copy binarised at grey level 100. Near log E 0.4, R (which
  dips to σ_D 0.0025) crosses the flat G curve; slope continuity assigns the lines.
- **MTF:** below about 20 c/mm all three curves share one band. They are split by line
  width, assuming the order G, R, B from the top as at higher frequencies. There, each
  curve is uncertain by about 2 px (about 4% in response).
- **Spectral sensitivity:** the graph floor is log S −3.0. The steep flanks are traced
  row by row.
  - Below −1.7, the yellow flank runs along the 500 nm gridline for about 25 px and is
    interpolated there.
  - At about 585 nm, magenta's fall and cyan's rise touch for about 25 px; the
    assignment follows slope continuity.
  - Two near-vertical lines at about 370–400 nm are unlabelled
    (`short_wave_tail_a/b`). They share one line above −1.0 and fork below it. They are
    most likely the intrinsic blue sensitivity of the green- and red-sensitive layers,
    but the sheet doesn't say which is which.
- **Spectral dye density:** each curve is traced alone through the crossings. The cyan
  hump at about 395 nm and the magenta bump at about 430 nm are assigned by continuity.
  The printed x labels don't line up with the axis ticks, so the calibration uses the
  ticks. The resulting dye peaks (446 / 542 / 658 nm) are plausible for print dyes.
- **Units:** spectral sensitivity is in erg/cm², not lux-s.

## How Step 14 uses the data (`filmsim/print_2383.py`)

- **The visual neutral is a total density.** Kodak's visual neutral reads exactly 1.000
  visual density under xenon, which validates the trace. But it isn't the sum of the
  three dye curves: the difference is about 0.07 D across the spectrum (0.11 in the
  blue), RMS 0.076. Its Status A is 0.097 / 0.076 / 0.069 (B/G/R), close to the
  curves' D-min of 0.11 / 0.05 / 0.05. So the difference is D-min. The model uses
  D-min(λ) = visual neutral − Σ dyes, smoothed over 15 nm. A least-squares check gives
  neutral ≈ 1.08 Y + 1.04 M + 1.04 C + 0.033 (RMS 0.009), so the dyes are close to
  their stated normalization.
- **Xenon CCT barely matters.** The visual neutral stays neutral (Δuv < 0.001) under any
  blackbody from 3200 to 8000 K, so the data hardly constrain the xenon spectrum. The
  model uses a 6500 K prior.
- **Tone model, no fit.** At each log E the three Status A densities are inverted
  exactly (to 1e-15) into the three dye amounts. Below each curve's first point the
  curve is held flat.
- **Toe neutrality (finding, not tuned).** A print grey scale from the model drifts warm
  in the print toe: C* about 5–6 against D-min at print densities 0.3–0.6, b* about +4.
  This happens even when the negative's printing densities are exactly parallel, so it
  comes from these curves. It amounts to about 0.03 D more blue density in the toe,
  about two pixels on this graph, where the G and R toes also overlap (see above).
- **Printing.** The model uses 2383's spectral sensitivity at D 1.0 times a 3200 K lamp
  prior, over 400–720 nm (where the negative's dye data and these curves overlap). The
  unlabelled short-wave tails are not used.

