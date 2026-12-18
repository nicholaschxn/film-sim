# CLAUDE.md

Guidance for Claude Code when working in this repository. `PLAN.md` is the source of
truth; this file summarizes it. If they disagree, follow `PLAN.md` and update this file.

## Project

A physics-based film simulation that "develops" RAW photos the way real film would,
calibrated against published Kodak datasheets. Command-line Python prototype for Apple
Silicon (this Mac: Apple M1). A native Swift + Metal app comes later and reuses the
prototype's Metal kernels.

- **First stock:** EASTMAN DOUBLE-X Negative Film 5222 (B&W).
- **Later:** KODAK VISION3 500T 5219 (color negative) printed to VISION Color Print
  Film 2383.

The repo is public and doubles as a portfolio project: keep the README clear enough
for a reviewer to understand in two minutes, and update it at each checkpoint.

## Ground rules

1. **Physical units everywhere.** Grain sizes in µm, film dimensions in mm (35mm still
   frame = 36 × 24 mm), exposure in lux-seconds, density as log10 opacity. Convert to
   pixels only at the render step.
2. **Deterministic.** All randomness comes from seeded, hash-based generators. Same
   input + parameters + seed → identical output.
3. **Two renderers.** A slow, clear NumPy reference (small crops only) and a fast MLX
   version using `mx.fast.metal_kernel`. The MLX version is tested against the
   reference and uses the same hashing.
4. **Every fitted number has a source.** Datasheet values live in `data/` with the
   publication, page, and graph they came from.
5. **Development conditions are part of the stock.** A fit is only valid for the
   developer, time, and temperature the datasheet was measured under.

## Workflow rules

- Work through the steps in order. **Each step ends with a checkpoint; don't start the
  next step until the current one passes.** Stop for the user's review at checkpoints.
- One logical change per commit, with a clear message.
- Never commit `raw/` or `datasheets/` (both gitignored). Link to Kodak's PDFs in the
  README instead. Only commit photos the user took, as small JPEG previews in
  `docs/images/`.
- CI (GitHub Actions) runs the NumPy reference and analytic-model tests. MLX/GPU tests
  run locally only — mark them so CI can skip them.

## Environment

```bash
source .venv/bin/activate      # Python 3.13 venv
pip install -r requirements.txt
# optional, to re-digitize datasheets: pip install -r requirements-digitize.txt
pytest
```

Stack: `mlx`, `numpy`, `scipy`, `rawpy`, `matplotlib`, `tifffile`, `pytest`.

## Layout (planned)

```
data/double_x_5222/   digitized curves as CSV + source notes (README.md)
data/vision3_5219/    same for VISION3 500T 5219 (colour negative)
data/vision_2383/     same for VISION 2383 (colour print)
data/filters/         camera filters (WRATTEN 2 No. 85 series)
data/densitometry/    ISO Status M spectral products (ISO 5-3)
scripts/digitize_*.py datasheet digitizers (shared tools in digitize_common.py)
filmsim/model.py      analytic exposure/density model
filmsim/fit.py        fitting to datasheet curves
filmsim/grains.py     hashed grain generation
filmsim/render_ref.py NumPy reference renderer
filmsim/render_mlx.py MLX Metal renderer
filmsim/pipeline.py   RAW → exposure → develop → scan
filmsim/upsample.py   RGB → spectra (Jakob & Hanika 2019)
filmsim/layers.py     three-layer colour exposure (5219)
filmsim/densitometry.py Status M densities from spectra
filmsim/colour.py     colour tone model (layers → dyes → Status M)
filmsim/fit_colour.py fitting it to the 5219 curves
filmsim/measure.py    density, granularity, MTF measurement
tests/                pytest
notebooks/            calibration plots
develop.py            CLI entry point
```

## Steps

1. **Collect datasheet data** — digitize Double-X 5222 characteristic curve, RMS
   granularity (+ measurement conditions), MTF, spectral sensitivity, and processing
   conditions. Checkpoint: each CSV plotted over its original with no visible
   mismatch; conditions in `data/double_x_5222/README.md`.
2. **Analytic tone model** — Poisson grain placement, log-normal sizes, Poisson photon
   absorption, threshold development, Boolean-model coverage → expected density;
   fit with `scipy.optimize`. Checkpoint: density error ≤ 0.05 across toe to shoulder
   (provisional).
3. **NumPy reference renderer** — hash-per-cell grains, Newson-style Monte Carlo
   coverage. Checkpoint: grainy uniform patch, same seed → identical output.
4. **Agreement test** — virtual step wedge; rendered mean densities match the
   analytic model within MC noise (pytest).
5. **MLX renderer** — port to Metal kernels, identical grains. Checkpoint: matches
   reference (local pytest).
6. **Full pipeline** — linear RAW via `rawpy` → lux-seconds (documented anchor) →
   RGB-weighted spectral sensitivity → develop → simple scan inversion → 16-bit TIFF.
   Checkpoint: `python develop.py raw/photo.dng` looks believable.
7. **Granularity and MTF** — match Kodak's RMS granularity (~10%) and MTF; re-check
   the tone fit.
8. **Speed** — 24 MP frame end to end, provisional target < 10 s; add a preview mode.

Colour phase (VISION3 500T 5219 printed on VISION 2383; details in `PLAN.md`):

9. **Collect 5219 and 2383 datasheet data** — checkpoint: every curve plotted over
   its original with no visible mismatch; conditions in both data READMEs.
10. **Spectral exposure** — camera RGB → spectra → three-layer exposure; checkpoint:
    EI 500 at 3200 K vs. 320 at 5500 K + No. 85 within ⅓ stop.
11. **Colour tone model** — per-layer grain + dye clouds; R/G/B within 0.05 D.
12. **Three-layer renderer** (reference + MLX).
13. **Interlayer effects and halation** (unfitted priors).
14. **Printing on 2383** — neutral prints neutral; LAD prints at 1.0; `--stock 5219`.
15. **Colour speed and preview.**

## Conventions to record here as they're decided

- RAW → lux-seconds anchor convention (Step 6): **averaging meter at EI 250** (see the
  Step 6 notes below).
- Grain size distribution: log-normal (starting assumption).
- **Characteristic curve fit (decided 2026-12-18): fit all five development times**
  (4, 5, 6½, 9, 12 min in D-96 at 21 °C) from H-1-5222, not only the recommended one.
  The 6½ min curve (γ 0.66) is the reference process: it falls in Kodak's control
  gamma of 0.65–0.70 and matches the conditions of the MTF, granularity and EI data.
  The other four support push/pull. Development time is a stock parameter (rule 5).
- Datasheet curves are digitized by `scripts/digitize_5222.py`, which reads the PDF in
  `datasheets/` and writes `data/double_x_5222/`. Load them with
  `filmsim.datasheet.load_csv()`. `scripts/check_overlay_5222.py` writes overlay checks
  to `out/` (gitignored, because they contain Kodak graphics).
- **Tone model (Step 2, 2026-12-18):** `filmsim/model.py` is a Boolean model with
  **two blended log-normal crystal populations** (fast/large and slow/small). Each has
  Poisson photon absorption and a log-normal per-grain photon threshold. One
  population passed the 0.05 target only with an implausible ~3-decade threshold
  spread and too-low base + fog. Fitted parameters are in
  `data/double_x_5222/tone_fit.json` (regenerate with `scripts/fit_tone_5222.py`; a
  test checks the JSON matches a refit). Per-time thresholds and grain size are fitted
  independently at each development time.
- **Fixed priors** (Step 2; the size scale was set in Step 7):
  - crystal radii 0.3409 / 0.1705 µm: the Step 2 placeholders 0.50 / 0.25 scaled by
    0.6819 to match Kodak's granularity. The ratio of 2 and the ln-sd 0.30 are still
    priors;
  - quantum efficiency 0.3 (only its ratio to the threshold is identifiable);
  - developed radius ratio 1.3 at 6½ min (only density × ratio² is identifiable).

  The Step 3 renderer must draw grains from exactly these distributions, so that
  Step 4 can compare against `model.density()`.
- Base + fog = one fitted base density + net fog(t) from the datasheet's time-fog inset
  (axis units × 0.01, an assumption noted in that CSV).
- Exposure → photons: `filmsim.units` (5500 K blackbody for daylight sensitometry,
  photons counted over 400–700 nm, about 1.09e4 photons/µm² per lux-s).
- **Shoulder (decided 2026-12-18): keep the model's extrapolation, as an assumption.**
  The tone model is only constrained up to log E −0.4. Above that it rolls off toward
  the every-grain-developed ceiling (D ≈ 1.95 at 6½ min), which the datasheet neither
  supports nor contradicts. The top of the data already bends slightly: the 6½ min slope
  falls from 0.68 to 0.58 over the last 0.8 log E.
  - With the Step 6 anchor, log E −0.4 is 3.5 stops above metered grey, so diffuse
    whites stay inside the data.
  - `develop.py` reports the fraction of pixels above log E −0.4.
  - Don't widen the size spread or add populations to move the shoulder without data.
- The datasheet's 9 min curve is out of family with the other four (see the data
  README). Don't tune toward it at the expense of the others.
- **Reference renderer (Step 3, 2026-12-18):** `filmsim/grains.py` and
  `filmsim/render_ref.py`.
  - Each grain population has its own cell grid, side = 2 × its largest crystal radius
    (`CELL_FACTOR`). The layout depends only on crystal sizes, so the same film carries
    the same crystals whatever the exposure or development.
  - Everything per crystal is hashed from (seed, population, cell x, cell y, index,
    stream), using Wellons' `triple32` hash chained over the keys.
  - Uniforms use 23 bits + ½, so they are exact in float32. Normals use Box-Muller,
    clipped at |z| ≤ 5.
  - Photon draw: N ~ Poisson(λ) by inverse CDF of a hashed uniform. "Developable" is
    tested as `u < gammainc(ceil(k), λ)`, so N is never formed explicitly. Step 5
    needs a Metal `gammainc`.
  - Developed radius is g(t) × crystal radius. There is no separate per-grain random
    developed size yet.
  - Pixels are Newson-style Monte Carlo: Gaussian offsets (σ = 0.5 px by default),
    hashed per global pixel index, so adjacent crops tile exactly.
- **Monte Carlo cost finding (matters for Steps 5 and 8):** when pixels are much
  larger than grains, Newson MC needs many samples before sampling noise drops below
  grain noise. At 6 µm/px (24 MP full frame) σ_D settles only around n ≈ 2000. With
  n = 32, σ_D is about 2.6× too high, although the mean stays unbiased. Pure per-pixel
  MC at full resolution is far too slow for the < 10 s target. Plan a different
  estimator for large pixels, and settle this before writing the Metal kernels.
- **Agreement test (Step 4, 2026-12-18):** `filmsim/measure.py: patch_density` gives
  macro density (−log10 of mean T) with a block standard error over 8 × 8 blocks.
  - Validated against seed-to-seed scatter with 240 seeds: block SE / true SE =
    1.09 ± 0.05. The hash also showed no per-seed bias over 200 seeds.
  - `scripts/step_wedge_5222.py`: 21 steps × 5 development times, independent seeds.
    Result: χ² = 99 / 105 (p = 0.65), typical error 0.003 D. Rerun with the Step 7
    calibrated stock: χ² = 95.0 / 105 (p = 0.75).
  - The same renders reject thresholds ±3%, photon absorption without Poisson noise,
    and base + fog + 0.005 (all p < 1e-250).
  - `tests/test_agreement.py` is the CI-sized version (11 steps at 6½ min, plus the
    wrong-model rejection).
- **Large-pixel estimator (decided 2026-12-18): lattice sampling.** Each pixel averages
  T over a regular L × L grid of points inside it (a pixel-sized box aperture).
  - L comes from a physical pitch, `lattice_um = 0.2` (L = 30 at 6 µm/px). There,
    pixel σ_T/T is within about 1–3% of converged (measured at log H −1.6 and −0.6,
    L = 4…48).
  - The Gaussian Newson mode stays available in both renderers.
  - A box aperture gives more pixel noise than the old Gaussian σ = 0.5 px window
    (σ_D 0.12 vs 0.08 at log H −1.6). Step 7 calibrates granularity anyway.
- **MLX renderer (Step 5, 2026-12-18):** `filmsim/render_mlx.py`, a single
  `mx.fast.metal_kernel` with one thread per output pixel.
  - Each thread walks the cells that can reach its pixel and generates each crystal
    once. Cheap rejects come before the threshold and photon draw. Coverage is stored
    as bits. Images are processed in row bands, which join exactly. Each band is given
    neighbouring exposure rows as a margin; see Step 6.
  - Same hashes and sample points as the reference. The match: 5 of 38,400 pixels
    differ, each by one sample point (float32 rounding at disc edges), including
    origins about 36 mm into the film.
  - Precision rules:
    - positions are relative to the pixel, with the cell size split hi + lo;
    - the photon test uses an exact Chernoff shortcut, plus series / continued-fraction
      `gammainc` with a Stirling-form prefactor;
    - **use `metal::precise::log/exp` in the incomplete-gamma code.** Metal's default
      versions are low precision even in MLX "safe" math mode, which made `gammainc`
      about 1% wrong for a > 10⁴. Elsewhere, default precision is fine and about 40%
      faster.
  - Opaque grains only (opacity = 1). The lattice holds at most 32 × 32 points per
    pixel in registers before spilling.
  - GPU tests are in `tests/test_render_mlx.py` (`pytest.importorskip("mlx.core")`, so
    CI skips them). The wedge on MLX gives χ² = 80 / 105 (p = 0.97).
- **Speed (input for Step 8):** a 24 MP frame at 6 µm/px with a 30 × 30 lattice takes
  about 80–190 s on this M1, depending on density. That's about 400× faster than the
  NumPy reference, but 8–19× short of the 10 s target. Most of the cost is crystal
  generation: about 7e9 crystals per full frame, regenerated about 3× because of pixel
  margins.
- **Full pipeline (Step 6, 2026-12-18):** `develop.py` → `filmsim/rawfile.py`,
  `filmsim/spectral.py`, `filmsim/pipeline.py`.
  - **RAW:** `rawpy` pixels (linear DNG: `raw_image_visible`, already linearized;
    otherwise demosaiced to camera colour, unity WB, linear). Colour from the DNG tags
    (DNG 1.6 §6): XYZ→camera = AnalogBalance · ColorMatrix(T), interpolated at the
    as-shot neutral's CCT. No chromatic adaptation: film sees the scene's real light.
    The sample RAWs are iPhone ProRAW, which bakes the white balance into AnalogBalance
    and has AsShotNeutral = 1. The non-DNG path is untested.
  - **Spectral weighting:** the film sensitivity is fitted as a·X + b·Y + c·Z (CIE 1931
    CMFs from Wyman et al. 2013), normalised so 5500 K gives F = Y; the datasheet lux-s
    stay daylight lux-s. It uses the D 1.0 sensitivity curve, whose 3200 K / 5500 K
    speed ratio of 0.81 matches EI 200 / 250. The D 0.3 curve gives 0.68.
  - **Anchor:** an averaging reflected-light meter. Meter reading = arithmetic mean of
    photopic Y over the frame. ISO 2720 gives H_m = q·K/EI = 0.65 · 12.5 / 250 =
    0.0325 lux-s (log −1.49) at the meter reading. Each pixel gets
    H = H_m · 2^ev · F / meter. The camera's own exposure (ProRAW data × 2^Baseline
    Exposure, grey 0.18) was 1–2.4 EV darker on the samples and is not used.
  - **Film format:** the image long edge = 36 mm. An iPhone 4:3 frame is 36 × 27 mm at
    4.46 µm/px (8064 px). The lattice is capped at 32 × 32 (`--bin` previews get a
    coarser pitch).
  - **Scan curve** (`ScanCurve`):
    - L = 0.18 · 10^((D − D_m)/γ), with γ = Kodak's printed gamma for that time;
    - black point at base + fog;
    - extended-Reinhard shoulder, so the film's maximum density maps to white, with a
      pre-scale that keeps grey at 18%;
    - sRGB, 16-bit greyscale TIFF (parameters in the TIFF description); optional
      quality-95 JPEG.
    Because the scan normalises by γ, push/pull mostly changes grain, toe and shoulder,
    not overall contrast.
  - **Exposure margins (a Step 5 fix):** crystals are exposed by bilinear interpolation
    at their centres, clamped at the exposure array's edge. So crops, MLX bands and
    pipeline strips only joined exactly for uniform exposure; the Step 5 band test only
    used uniform exposure. Both renderers now take `exposure_offset` plus a margin of
    `render_ref.exposure_margin_px(...)`. MLX bands and pipeline strips pass real
    neighbours, and a crop equals the same region of the full frame.
  - **Speed:** a 48.8 MP ProRAW frame at 4.46 µm/px (lattice 23) takes about 140 s,
    peak memory 1.6 GB. `--bin 4` takes about 60 s, because those pixels are big and
    capped at 32 × 32.
- **Granularity (Step 7, 2026-12-18):** `model.rms_granularity` is exact for the Boolean
  model. P(two points d apart both uncovered) = T² exp(Σ ρ E[P_dev · overlap area]).
  That covariance is integrated over the aperture's set covariance, then
  σ_D = σ_T / (T ln 10).
  - Kodak's conditions: net D 1.0, 48 µm circular aperture, 6½ min. Kodak's number is
    diffuse visual density; ours is the model's Status M density, an assumption
    (silver is close to neutral).
  - `measure.aperture_granularity` measures the same thing on rendered grain, with
    the aperture scanned over a uniform patch. The renderer agrees with the analytic
    value: 21.05 ± 0.05 vs 21.05 for the old stock (GPU test).
  - The Step 2 radii gave 21, i.e. grain 1.5× too coarse. Granularity is proportional
    to the crystal-size scale and the refit tone curve doesn't change (worst error
    0.0166 D at every scale). So `scripts/calibrate_granularity_5222.py` solves for
    the scale, 0.6819, by refit + brentq. The result is 14.00.
  - Scaling the developed ratio g instead was rejected: it would need g < 1, silver
    smaller than its crystal.
  - Granularity at the other development times is a prediction:
    4 min 11.4, 5 min 12.3, 9 min 15.5, 12 min 18.9.
- **MTF (Step 7, 2026-12-18):** `filmsim/spread.py`.
  - **Model:** scattering in linear light (two Gaussians: σ 2.33 / 6.96 µm, weights
    0.35 / 0.65) × adjacency in log exposure (an unsharp mask, gain 0.235,
    σ 106 µm). Small-signal response S(f)·A(f).
  - **Fit** to `mtf.csv` in log response: 1.8% RMS, 4.9% worst, over 2.5–100 c/mm
    (`scripts/mtf_5222.py` → `mtf_fit.json`). The rise above 100% (peak 124% near
    5 c/mm) is the adjacency effect, so the model is only constrained above 2.5 c/mm.
  - **Rendered check:** sine waves through the spread, rendered on MLX at 0.5 µm/px,
    measured Kodak's way (slit mean T → density → effective exposure through the
    curve → modulation). They match the fit within about 1% at 2.5–100 c/mm. Test
    patterns sit at net D 1.0, an assumption: the datasheet doesn't state a level.
  - **Pipeline:** the spread is applied to the exposure map before development, at the
    pixel grid; `--no-spread` turns it off. Grain is rendered afterwards, so the spread
    leaves granularity unchanged.
  - **Exactness:** separable `gaussian_filter` (truncate 4) gives bit-identical crops
    given `margin_px`. At 4.46 µm/px that margin is about 100 px, almost all of it for
    the 106 µm adjacency kernel. Strips read that much extra input.
  - **Caveat:** adjacency is really nonlinear (developer exhaustion). This linear
    log-domain filter only reproduces the small-signal response, so strong edges get
    multiplicative halos of up to about 24%.
- **Speed after Step 7 (input for Step 8):** a 48.8 MP frame now takes 300 s, against
  145 s before; peak memory 1.3 GB. CPU time is only 21 s, so the spread filters are
  cheap. The cause is the smaller calibrated crystals: 2.15× as many crystals per frame
  (ρ ∝ 1/s²). The 10 s target is now about 30× away.
- **Speed (Step 8, 2026-12-18):** no Xcode on this Mac (CommandLineTools only), so no
  Metal profiler. Profiling was done by ablating live code paths with
  `scripts/bench_render.py`, which projects full-frame kernel time from a 64–128-row
  strip at net D 0.3 / 1.0 / 1.6.
  - **Photon test:** the exact `gammainc` cost about half the kernel time. Now:
    Chernoff shortcuts → Peizer–Pratt normal approximation (default-precision math,
    GPU error ≤ 6e-5) → the exact `gammainc` only when |u − PP| < 3e-4. Decisions are
    identical: 0 of 4e6 differ in a test.
  - **Cell bounds:** the cell range uses `reach = rdev + 0.01 µm` with no spare cells,
    plus a position reject before the radius draw.
  - **Result:** the full 48.8 MP frame takes 305 → 169 s and is bit-identical to Step 7.
  - **Tried and dropped:** row-span coverage (slower). Lattice size matters little
    (L 4 → 32: 158 → 221 s).
  - **Remaining cost:** generating and testing about 1400 crystals per pixel. The
    estimated arithmetic is ~1e13 ops per frame, ~8 s at peak, so the kernel runs at
    ~5% efficiency. Under 10 s for exact grain would need a restructure (e.g.
    cell-centric generation), to be profiled with Xcode first.
- **Preview (Step 8):** `filmsim/preview.py`, `develop.py --preview` (binned 4 × 4 by
  default).
  - **Model:** exact mean T plus log-normal T noise (Gaussian in density) with the exact
    lattice-pixel covariance, Σ (L−|kx|)(L−|ky|) C(a·|k + mL|) / L⁴, built from
    `model.transmittance_covariance`.
  - **Noise:** a correlation kernel from the zero-phase spectral square root,
    interpolated per pixel over a log-exposure table (0.05 spacing). White noise is
    hashed per global pixel (`PREVIEW_TAG`), so strips and crops join exactly. It is
    not the same film as the full render.
  - **Agreement with MLX:** pixel variance within 0.3%, and 48 µm granularity
    13.85 vs 13.97. The GPU test is in `tests/test_render_mlx.py`.
  - **Not matched:** full renders have a pixel-density skew of ~0.55 at 4.46 µm; the
    preview has none.
- **Pipeline threads:** strips are prepared in a `ThreadPoolExecutor`
  (`PIPELINE_THREADS = 4`; scipy filters release the GIL).
  - Renderers with `thread_safe = True` (the preview) also render in the pool; MLX
    renders on the main thread while the pool prefetches.
  - The output doesn't depend on scheduling.
- **Timings (48.8 MP ProRAW, end to end):**

  | Mode | Time | Peak memory |
  |---|---|---|
  | exact | 173 s | 1.3 GB |
  | `--preview --bin 1` | 15 s | 2.2 GB |
  | `--preview` | 5–6 s | — |
- **Colour datasheets (Step 9, 2026-12-18):** `scripts/digitize_5219.py` and
  `scripts/digitize_2383.py` write `data/vision3_5219/` and `data/vision_2383/`.
  `scripts/check_overlay_colour.py` writes overlays to `out/step9/` (gitignored).
  - Shared tools in `scripts/digitize_common.py`: `trace_crossing` /
    `trace_crossing_rows` follow one curve through crossings (straight-line prediction,
    merged runs coasted over); `remove_grid`; `split_by_component_size` (dots vs.
    lines vs. letters). The 5222 CSVs regenerate byte-identical.
  - Lessons: the column tracer's row mode (`trace(steep=...)`) runs past its x stop and
    swaps lines at crossings, so cut column passes where a flank begins and row-trace
    the flank. Where two lines cross at a shallow angle, trace both sides and
    interpolate the crossing. Overlays hide branch swaps on near-vertical flanks;
    `tests/test_datasheet_colour.py` checks second differences, layer order and
    monotonicity to catch them.
  - Conditions differ: 5219 is ECN-2, Status M, 3200 K 1/50 s; 2383 graphs are
    ECP-2D (text says ECP-2E), Status A, 1/500 s + heat glass. 5219's granularity
    x axis is relative (tie it to lux-s through the density curves).
  - 2383 graphs are small (1 px = 0.016 D / 1.5 nm), and several curve pairs overlap
    within 1–3 px; the CSV headers and data READMEs record each resolution choice.
- **Spectral exposure (Step 10, 2026-12-18):** `filmsim/upsample.py`, `filmsim/layers.py`,
  checked by `scripts/spectral_exposure_5219.py` (writes
  `docs/images/step10_spectral_exposure.png`).
  - **Upsampling:** Jakob & Hanika 2019 sigmoid-polynomial reflectances,
    r = S(c0 t² + c1 t + c2) on 360–830 nm, lit by the scene illuminant.
    - Fitted with a vectorized Levenberg–Marquardt in CIELAB, starting from mid grey and
      blending in the target.
    - Colours are handled the PBRT-v4 way: illuminant-relative Rec.2020 RGB (the
      illuminant maps to 1, 1, 1), scale = 2 × max channel, so the table is three cube
      faces × 64 × 64 nodes.
    - Any spectral integral (layer exposure, XYZ) is tabulated at the nodes and
      interpolated bilinearly.
    - The illuminant is a blackbody at the as-shot CCT, rounded to 50 K. Tables are
      cached; one takes about 5 s to build.
    - XYZ round trip over the sRGB gamut: worst relative error 6e-7. The only unfitted
      nodes (ΔE > 0.01, under 1%) sit at the Rec.2020 primaries, which no reflectance
      can reach.
  - **Units (decided):** layer exposures are **3200 K-equivalent lux-s**,
    H_k = ∫ h T S_k dλ / ρ_k, where ρ_k is the layer's response per lux-s of 3200 K
    blackbody light.
    - A grey surface under 3200 K exposes every layer at its photopic exposure, so each
      layer's characteristic curve (measured with 3200 K light) can be read at H_k
      directly.
    - The anchor is the Step 6 averaging meter at EI 500 (Kodak's 3200 K rating).
  - **Data:** S_k comes from `spectral_sensitivity.csv` and is zero outside the graph
    (370–680 nm overall). The No. 85 filter is read exactly from Kodak's vector PDF by
    `scripts/digitize_wratten85.py` into `data/filters/`. It covers 400–700 nm only and
    is held constant outside.
  - **Results:**
    - 5500 K behind a No. 85 gives B −0.42, G −0.72, R −0.70 stop vs. 3200 K. The
      ISO 5800-style combination √(G × slowest) gives EI 303, against Kodak's 320
      (−0.08 stop).
    - The No. 85's photopic factor is −0.66 stop, against Kodak's ⅔.
    - Unfiltered 5500 K: B +1.37, G +0.16, R −0.52 stop.
  - **Finding (not fixed):** the spectral-sensitivity graph and the 3200 K
    characteristic curves agree on where D-min + 0.2 is reached for G (+0.04 log E)
    and R (+0.07), but blue reads 0.20 log E faster on the spectral graph. A UV cut
    explains only about 0.04 of that gap. The likely cause is interimage (DIR) effects:
    spectral sensitivity is measured with narrow-band light, the curves with white
    light. The 3200 K-equivalent units make the pipeline independent of the gap.
    Revisit it in Step 13.
  - **Speed:** a full 48 MP layer-exposure map takes about 10 s in NumPy.
- **Colour tone model (Step 11, 2026-12-19):** `filmsim/colour.py`, `filmsim/fit_colour.py`,
  `filmsim/densitometry.py`. `scripts/fit_tone_5219.py` writes
  `data/vision3_5219/tone_fit.json` and `docs/images/step11_colour_tone.png`; a test
  checks the JSON matches a refit (~16 s).
  - **Model:** each layer (B, G, R) is the Step 2 Boolean model: two log-normal
    populations, Poisson absorption, log-normal thresholds.
    - A layer's `model.density` is read as its **dye amount** c_k: the density its dye
      adds at the dye's peak. Kodak's single-dye curves are peak-normalized.
    - Fog is a dye amount per layer, carried in `base_fog_density`.
    - Spectral density: D(λ) = D-min(λ) + Σ c_k a_k(λ), with the datasheet's dye curves
      and D-min (400–800 nm). Dyes add linearly (thin dye clouds, Beer–Lambert); Step 12
      revisits this with the cloud density that granularity needs.
    - R/G/B densities are **Status M of D(λ)**, never assumed.
    - Exposure is in 3200 K-equivalent lux-s (Step 10), so a neutral has equal H_k.
  - **Status M:** ISO 5-3 Table 4 (log10 spectral products, 10 nm, with extrapolation
    slopes), from the public ANSI/NAPM IT2.18-1996 scan on law.resource.org.
    `scripts/transcribe_status_m.py` reads the text layer by position; the result was
    checked against the page image. The CSVs are in `data/densitometry/`.
  - **Data correction (Step 9):** the 5219 midscale neutral and D-min curves are total
    densities (D-min included); only the single dyes are net and peak-normalized. The
    evidence:
    - the neutral = 0.975 × D-min + 0.80 Y + 0.72 M + 0.75 C (0.013 D RMS);
    - its Status M densities (B 1.575, G 1.337, R 0.851) sit on all three curves at
      log E −1.61 ± 0.02.
  - **Fixed priors:** radii 0.50 / 0.25 µm (placeholders; Step 12 sets the scale from
    granularity), ln-sd 0.30, q 0.3, dye-cloud radius ratio 1.3, all the same for every
    layer.
  - **Fit:** all three layers jointly, 21 parameters: per layer, density, threshold
    median and threshold spread for each population, plus fog. Fitted over the whole
    graph, log E −3.95 to +0.98.
    - Worst error B 0.0071, G 0.0054, R 0.0047 D (target 0.05).
    - Converges in 19 evaluations, 16 s; three perturbed starts reach the same
      parameters.
  - **Checkpoint 2, midscale neutral:** the exposure is set by matching Status M green,
    giving log E −1.63. The model spectrum matches Kodak's within 0.014 D RMS (worst
    0.050) over 410–780 nm. The best any mix of these three dyes can do is 0.010.
    Model dye amounts are 0.77 / 0.70 / 0.72; the direct decomposition gives
    0.78 / 0.70 / 0.74.
  - **D-min:** the model gives 0.839 / 0.579 / 0.186, against the curves'
    0.841 / 0.584 / 0.189 (B/G/R).
    - Kodak's D-min spectrum alone gives 0.830 / 0.553 / 0.163; fog dye makes up the
      rest (G 0.015, R 0.014, B 0 at its bound).
  - **Threshold spreads:** the slow population needs ln-sd 2.8–3.0 in every layer (a
    factor of about 18 per sd); the fast one needs 1.0–1.25. Read these as effective
    spreads standing in for the real film's three sublayers per colour. A third
    population would narrow them, but the data don't require it.
  - **Shoulder:** the curves are still rising at log E +1, which is about 9 stops over
    metered grey at EI 500. The model's ceilings are 2.16 / 2.06 / 1.98 (dye amounts),
    so practical exposures stay inside the data.
