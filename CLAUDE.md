# CLAUDE.md

Guidance for Claude Code when working in this repository. `PLAN.md` is the source of
truth; this file summarizes it. If they disagree, follow `PLAN.md` and update this file.

## Project

A physics-based film simulation that "develops" RAW photos the way real film would,
calibrated against published Kodak datasheets. Command-line Python prototype for Apple
Silicon (this Mac: Apple M1). A native Swift + Metal app comes later and reuses the
prototype's Metal kernels.

- **First stock:** EASTMAN DOUBLE-X Negative Film 5222 (B&W).
- **Then:** KODAK VISION3 500T 5219 (color negative) printed to VISION Color Print
  Film 2383, and KODAK VISION3 250D 5207 (daylight color negative) on the same print.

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
data/vision3_5207/    same for VISION3 250D 5207 (daylight colour negative)
data/filters/         camera filters (WRATTEN 2 No. 85 series)
data/densitometry/    ISO Status M spectral products (ISO 5-3)
scripts/digitize_*.py datasheet digitizers (shared tools in digitize_common.py)
filmsim/model.py      analytic exposure/density model
filmsim/fit.py        fitting to datasheet curves
filmsim/grains.py     hashed grain generation
filmsim/render_ref.py NumPy reference renderer
filmsim/render_mlx.py MLX Metal renderer
filmsim/pipeline.py   RAW → exposure → develop → scan
filmsim/stocks.py     colour negative registry (product code → data, reference light, EI)
filmsim/upsample.py   RGB → spectra (Jakob & Hanika 2019)
filmsim/layers.py     three-layer colour exposure (5219)
filmsim/densitometry.py Status M densities from spectra
filmsim/colour.py     colour tone model (layers → dyes → Status M)
filmsim/fit_colour.py fitting it to the 5219 curves and granularity
filmsim/render_colour.py three-layer rendering (reference or MLX per layer)
filmsim/halation.py   halation from the film base (rem-jet / removed)
filmsim/interlayer.py interlayer (DIR) inhibition between colour layers
filmsim/develop_colour.py colour chain: spread → halation → adjacency → interlayer → dyes
filmsim/print_2383.py  printing on 2383: printer, print tone, xenon viewing, display
filmsim/pipeline_colour.py RAW → 5219 → 2383 print (or scan) → sRGB TIFF
filmsim/preview.py    statistical grain preview (B&W lattice pixels; colour box pixels)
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
16. **VISION3 250D 5207** — digitize, fit, wire up `--stock 5207` on the generalized
    pipeline; checkpoint: EI 64 (3200 K + 80A) within ⅓ stop, the Steps 9–12 targets.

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
    and has AsShotNeutral = 1. Non-DNG RAWs (checked on Sony ARW, 2026-12-19) use
    LibRaw's single D65 matrix. The as-shot neutral is 1 / the camera's WB multipliers
    (`rawfile.neutral_from_white_balance`), and its CCT is the scene illuminant. Before
    this fix every non-DNG scene was taken as D65. Colours match LibRaw's own as-shot
    render.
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
  `filmsim/densitometry.py`. (Step 12 replaced the tone-only fit with a joint tone +
  granularity fit; see below. The numbers in this section are the Step 11 fit.)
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
- **Three-layer renderer (Step 12, 2026-12-19):** `filmsim/render_colour.py`, the
  coverage/fog extensions in `filmsim/model.py`, `render_ref.py` and `render_mlx.py`,
  and the joint fit in `filmsim/fit_colour.py`. `scripts/fit_stock_colour.py` (~1 hour)
  writes `data/vision3_5219/stock_fit.json` and `docs/images/step12_colour_stock.png`;
  `--from-json` redraws the figure. A test checks the stored parameter vector rebuilds
  the stored stock (a full refit is too slow for the suite).
  - **Why not additive dye clouds:** Kodak's granularity falls at high density, but
    for overlapping, additive clouds σ_D depends only on the mean coverage and can only
    rise. Additive clouds gave 2–4× too much grain at mid and high density.
  - **Coverage sublayers (decided):** each population is a sublayer whose covered
    points have density D_p (τ_p = 10^−D_p); overlapping clouds add nothing (coupler
    starvation). Mean T_p = τ + (1−τ)e^−m; covariance (1−τ)² e^−2m (e^μ(d) − 1);
    sublayers are independent, so T and E[T T'] are products. τ = 0 is exactly the
    opaque model. `Development.coverage_density` turns it on.
  - **Fog grains:** Kodak's toe granularity (σ B 0.028, G 0.0075, R 0.0055) needs
    grains that develop without exposure: a `fog_fraction` f of the fast crystals,
    P = f + (1−f)P_dev. Their dye is part of Kodak's D-min spectrum, so `dye_amounts`
    subtracts `fog_grain_amounts()`. Renderers rescale the photon uniform,
    u' = (u − f)/(1 − f), and fog crystals get u < f (`render_ref.fog_rescaled`).
  - **Channel granularity (exact):** a densitometer averages spectral transmittance over
    its aperture, and each sublayer point is either covered (dye D_p a_k(λ)) or not, so
    E[T_ch(x) T_ch(x + d)] = Σ_λλ' w w' C C' Π_kp (P00 + P01 (f + f') + P11 f f') with
    the two-point coverage probabilities from `model.coverage_terms`
    (`colour.channel_granularity`). One distance grid joins every sublayer's range;
    5 nm and 101 points per sublayer are within 0.4% of converged (~35 ms per exposure).
    - The linearised form σ_ch² = Σ_k J² σ_k² (J the Status M Jacobian) overstates
      granularity by up to ~12% at high density; it is exact only for thin dye (test).
      The first fit used it; it is kept as `channel_granularity_linear` for stage 2.
    - Checked against a render with point-sized pixels (0.05 µm, lattice 1, 6 µm
      aperture): G and R within 1%; B's absolute check suffers from its large clouds in
      a small patch, but its channel / layer ratio matches (0.82 vs 0.83).
    - Rendered per-pixel spectra (from pixel-mean dye amounts) sit between the exact
      and the linearised forms, since averaging layer amounts before forming spectra is
      a partial linearisation. Steps 14–15 should average spectral (or channel)
      transmittance over points instead.
  - **Granularity axis:** relative; tied to lux-s by one offset, log E = rel − 3.836,
    from the graph's own density curves (per channel B −3.755, G and R −3.875).
  - **Joint fit:** 37 parameters (per layer: two sublayers × ln density, ln threshold,
    ln threshold sd, ln cover density; fog; two ln radii; fog fraction). Residuals are
    density errors plus `GRAIN_WEIGHT` (0.4) × ln(model σ / Kodak σ); with the linear
    form, 0.2 gave tone 0.020 but grain worst 12–17%. Three stages (`fit_stock`):
    1. tone only, cover density 6 (38 evaluations);
    2. joint with the linearised granularity (54 evaluations, ~8 min);
    3. joint with the exact granularity, from stage 2 (34 evaluations, ~50 min).
    Going straight from 1 to 3 converged elsewhere: no blue fog grains, 0.72 of cyan
    fog dye, blue granularity 31% RMS off.
  - **Results:** tone worst B 0.022, G 0.011, R 0.009 D (target 0.05). Granularity
    RMS / worst: B 3.0 / 7.4%, G 3.9 / 8.9%, R 6.4 / 16.0% (target ~10%; R's worst
    point is the toe edge at log E −3.8, 4.8 vs 5.5). Midscale neutral 0.013 D RMS
    (floor 0.010). D-min 0.841 / 0.582 / 0.192 vs. 0.841 / 0.584 / 0.189.
  - **Parameters to keep an eye on:**
    - the G fast sublayer's radius sits on its 3 µm bound (cloud 7.8 µm across, faint,
      cover density 0.13): large, faint clouds are plausible under starvation, but it
      is a bound;
    - B fog fraction 0.25 puts 0.44 of yellow fog dye inside Kodak's D-min spectrum to
      reproduce blue's toe grain. Instrument noise in Kodak's blue channel can't be
      ruled out;
    - slow-sublayer threshold sds are now 3.0–4.8 (effective spreads, as in Step 11);
    - radii: fast B 1.05, G 3.0, R 0.43 µm; slow B 0.37, G 0.14, R 0.11 µm; cover
      densities fast 0.98 / 0.13 / 0.71, slow 1.54 / 2.00 / 1.41.
  - **Rendered checks** (`scripts/step_wedge_colour.py`, MLX):
    - wedge, 17 steps × 3 layers at 6 µm/px: χ² = 39.2 / 51 (p = 0.89), typical error
      0.0002 D. The same renders reject additive clouds, no fog grains and thresholds
      ±3% (χ² ≥ 1.5e4);
    - per-layer 48 µm granularity at five exposures (2 µm/px, resolving lattice) vs
      `model.rms_granularity_at`: χ² = 18.1 / 15 (p = 0.26), mean −1.2%;
    - per-pixel Status M granularity vs the exact form: −8…+7% (per-pixel spectra are a
      partial linearisation; see above).
  - **Renderers:** each layer is rendered as a B&W layer with seed
    `layer_seed(seed, k)`; `ColourRenderResult.status_m()` gives per-pixel Status M.
    MLX template `COVER = 1` keeps one coverage bit mask per sublayer and averages
    Π τ_p^bit over the lattice. MLX matches the reference on fitted-stock layers.
  - **MLX crystal counts (bug fix):** the per-cell Poisson inverse CDF started from
    e^−mean in float32, which underflows above mean ≈ 87 (the fitted B and G slow
    sublayers have ≈ 110–120 crystals per cell). Above mean 50 the kernel now starts
    7 sd below the mean with a Stirling-form pmf. 5222 (small means) is unchanged.
  - **Lattice pitch for colour (finding):** the 0.2 µm default doesn't resolve the
    fitted 5219's smallest dye clouds (0.27–0.35 µm across). It inflates 48 µm
    granularity by 12–14% in G and R; means stay unbiased.
    `render_colour.resolving_lattice_um(stock)` = half the smallest median cloud radius
    (0.068 µm) agrees with the analytic value within ~2%. The default stays 0.2 µm, so
    5222 is unchanged. Full-frame colour renders (Steps 14–15) need a finer pitch than
    the 32 × 32 lattice cap allows at 4.46 µm/px (L ≈ 66), or the preview's exact
    covariance.
  - **MTF:** per-layer `spread.fit_mtf` on Kodak's R/G/B curves (`scripts/mtf_colour.py` →
    `data/vision3_5219/mtf_fit.json`, `docs/images/mtf_5219.png`). Channel MTF is used
    as layer MTF (Status M Jacobian diagonal 0.85–0.90). Fit RMS / worst: B 1.1 / 4.2%,
    G 1.9 / 4.2%, R 1.9 / 4.1% over 2.5–80 c/mm; R is the sharpest (scatter σ 1.1 /
    5.2 µm). Adjacency is weaker than Double-X's (gain 0.07–0.16, σ 27–56 µm).
    Rendered sine waves (MLX, 0.5 µm/px, log E −1.6, three seeds) match the fit within
    about 1–3% at 2.5–80 c/mm; B is noisier (its large clouds), 13.0 ± 2.0 vs 16.1% at
    80 c/mm.
- **Interlayer effects and halation (Step 13, 2026-12-19):** `filmsim/halation.py`,
  `filmsim/interlayer.py`, `filmsim/develop_colour.py`; checked by
  `scripts/effects_5219.py` (writes `docs/images/step13_effects.png`) and
  `tests/test_effects.py`. **Both are unfitted priors** (Kodak publishes neither).
  - **Chain (`ColourProcess.effective_exposure`):** per-layer scattering (linear) →
    halation (linear) → per-layer adjacency (log) → interlayer → development (mean dye
    amounts, or grain at the effective exposures). `Spread` is split into `scatter` and
    `adjacency` for this; `apply` is unchanged. `load_5219()` loads stock + MTF with the
    defaults.
  - **Halation model:** light reaching the base reflects at its back surface and returns
    at r = 2 t tan θ. Diffuse (emulsion-scattered, Lambertian) light: Fresnel below the
    critical angle, total reflection above it, so a ring at r_c = 2 t tan θc = 238 µm and
    a tail (cut at 1.5 mm). Image-forming light: Fresnel (3.7%) into a disc of the lens
    cone's footprint (43 µm at f/2). Per layer, H_k += T_k · K ⊛ H_k, after scattering.
    Single reflection only.
  - **Halation priors:** base 130 µm (typical 35 mm acetate MP base; not on the sheet),
    n 1.48, diffuse fraction 0.5, T = B 0 / G 0.05 / R 0.25 (G/R sets the orange tint),
    rem-jet = reflectance 0.001 with no total reflection. `strength` scales T.
  - **Halation results:** with rem-jet (the default, as on the March 2022 sheet) the
    reflected fraction is 0.001 and uniform fields move ≤ 0.0001 log E. Without rem-jet
    (`halation.REMJET_REMOVED`, CineStill-style) 0.296 is reflected; the red layer gains
    +0.031 log E on uniform fields (the film is a little faster in red) and a +10-stop
    point light gets a red/orange ring, R +0.23 / G +0.10 D at 260 µm.
  - **Halation exactness:** FFT convolution with `np.pad` to `margin_px` (336 px at
    4.46 µm/px); crops agree with the frame to ~1e-12, not bit for bit. Step 14 strips
    need that margin, or a coarser grid for the wide kernel.
  - **Interlayer model (decided):** log H_k −= Σ_j M_kj · G_σ ⊛ [c_j(H_j) − c_j(H_k)],
    first order, on the mean dye amounts. Referencing each layer's extra development to
    what a neutral would give means **neutral scenes are unchanged exactly**, edges
    included: the datasheet curves already contain neutral inhibition, and each layer's
    own adjacency is in its MTF. σ = 10 µm prior. Off in `dc.load_5219()`; on in the
    pipeline's default look since Step 15 (see "Default look").
  - **Kodak-gap preset (`interlayer.kodak_gap_preset`):** Kodak's spectral sensitivity
    (narrow-band light, one layer exposed) vs. its 3200 K curves (white light), read at
    D-min + 0.2 in Status M: narrow-band faster by B +0.20 (0.04 of it a UV cut),
    G −0.04, R −0.07 log E. Cross-absorption alone predicts B −0.03, G −0.14, R −0.04.
    Each row of M (equal weight from the other two layers) is solved to its gap, with
    M ≥ 0: onto B 0.66, onto G 0.24, onto R 0 (clamped; residual −0.03, within reading
    error). It visibly saturates colours (blue patch +0.25 D in B). The figure and tests
    use it; whether it becomes the default is open.
  - **Checkpoint:** defaults leave the neutral curves at B 0.022 / G 0.011 / R 0.009 D
    worst error (unchanged); rem-jet removed: R 0.022; preset: unchanged (neutral).
- **Printing on 2383 (Step 14, 2026-12-19):** `filmsim/print_2383.py`,
  `filmsim/pipeline_colour.py`, `develop.py --stock 5219`; checked by
  `scripts/print_5219.py` (writes `docs/images/step14_print.png`) and `tests/test_print.py`.
  - **Status A:** ISO 5-3 Table 3, transcribed by `scripts/transcribe_status_m.py`
    (now both tables; one value is printed "2.383", so the regex takes `,` or `.`). The
    files are `data/densitometry/status_a*.csv`; `densitometry.status_a(D, wl)`.
  - **2383 D-min (data finding):** Kodak's visual neutral reads 1.000 visual density, but
    it is a total density: visual neutral − Σ dyes ≈ 0.07 D flat (0.11 blue), whose
    Status A (0.097 / 0.076 / 0.069) matches the curves' D-min. So D-min(λ) = that
    difference, smoothed over 15 nm.
  - **Print tone (no fit):** at each log E the three Status A curves are inverted
    exactly into dye amounts (`tone_table`, error 1e-15); curves are held flat below
    their first point. Toe dye amounts can dip slightly (cross-absorption).
  - **Printer:** τ_k = ∫ L T_neg S_k / ∫ L S_k over 400–720 nm (ISO printing density),
    with L a 3200 K lamp prior and S_k 2383's sensitivity at D 1.0. The layer log
    exposure is log τ_k + t_k (lights), and 1 printer point = 0.025 log E.
  - **Printer lights (decided):** solved so a grey at the meter reading prints neutral
    (a* = b* = 0 against the print's D-min under xenon) at visual density 1.0. 3200 K
    gives the LAD lights [1.802, 1.962, 1.862].
    - **Default: timed to the scene**, as a colour timer would: the grey is lit by the
      as-shot CCT (blackbody) through the camera filter. It goes through the whole effect
      chain, because interlayer inhibition is zero only for a 3200 K grey (missing this
      gave a blue cast with the preset).
    - `--one-light` uses the LAD lights. Daylight unfiltered then prints strongly blue
      (B +1.37 stops vs R −0.52).
    - Timing ignores `ev`, so `ev` acts as an exposure error, as in the B&W scan.
    - Daylight is +7 / +2 / −3 points from the LAD lights (+12 B with the preset).
  - **Viewing:** xenon = 6500 K blackbody prior. Kodak's visual neutral is neutral within
    Δuv 0.001 for 3200–8000 K, so the data barely constrain it. For the display:
    Bradford from print D-min to D65 (this sets D-min Y = 1), then sRGB. Mid-grey (LAD)
    lands at linear 0.112, darker than a scan's 0.18, as a projected print is.
  - **Viewing (`--view screen|theatre`, default screen):** `print_2383.Viewing` carries the
    projected print to a display in XYZ, at constant chromaticity.
    - **Surround (prior):** exponent 0.525 / 0.59 = 0.89 on luminance. This is CIECAM02's
      dark → dim surround (CIE 159:2004): equal J needs A_dim = A_dark^(c_dark / c_dim).
      Black and white stay fixed; LAD lands at linear 0.14 rather than 0.112.
    - **Flare (decided 2026-12-19, user's choice): off by default**, so blacks stay black.
      `--flare` adds it (alone: 0.005 = `PROJECTION_FLARE`, a typical theatre), in the
      projector's colour; it lifts the print's black to about that fraction of white.
    - `THEATRE` is the bare print. The Step 14 checkpoint (print densities) doesn't depend
      on viewing. `--surround-gamma` overrides the exponent. Dusk foregrounds stay dark:
      this is still a print. `--grade` is for open shadows.
  - **Lookup tables:** 49³ trilinear tables over negative dye amounts → log10 τ and
    print dye amounts → log10 XYZ, built on 1 nm grids. The 2 nm grids gave 0.006 log
    error, which came from the wavelength step, not the grid; now the max is 0.0004 /
    0.0008. Printing 1 MP takes 0.3 s.
  - **Scan (`--scan`):** each Status M channel goes through a Step 6 `ScanCurve` (γ = the
    channel slope over ±0.5 log E around grey), grey-balanced like the print. Film
    channels are used as sRGB channels.
  - **Automatic grade (`--grade [strength]`, implies `--scan`):** `pipeline_colour.Grade`
    models the scanner operator, not the film (a Frontier/Noritsu-style auto grade). It
    sets levels from the frame's luma percentiles 0.1 / 99.9 (one subsampled grain-free
    scan of the whole frame, so crops match), applied identically to every channel, with
    the stretch capped at 2.5×. Then (1−k)·x + k·smoothstep(x), with k 0.5 by default.
    The scan's Status M goes through a 49³ lookup table (error 1e-4 D); per-pixel spectra
    made scans about 2× slower than prints. A no-grain preview takes 10–19 s per 12 MP
    ProRAW.
  - **Pipeline:** strips carry real neighbours: effects margin (spreads + interlayer)
    plus crystal reach. Halation (kernel ~3 mm) is computed once over the whole frame on
    a ~20 µm grid (block means; bilinear back, light only), skipping the ≤ 7 µm scatter
    on that grid. Crops match the frame to ±1 code value (FFT rounding).
    `layers.layer_exposure_maps(binning=n)` averages camera pixels before the lookup.
  - **Checkpoint results:**
    - LAD prints at visual density 1.0000, a* = b* = 0;
    - 3200 K grey scale: C* < 1.5 from −6 stops to grey;
    - above grey it drifts warm to C* 5.7 at +2 stops (b* ≈ +4), then 2.7 at +4. Even
      with exactly parallel negative printing densities it stays (b* +3.9 at +2), so it
      comes from 2383's toe curves (~0.03 D, two pixels of that graph). Recorded, not
      tuned;
    - photos look believable (`docs/images/step14_prints.jpg`; only the user's own
      photos, small JPEGs).
  - **Interlayer default:** with the preset, skies and colours are clearly richer.
    Without it they look flat and greyish. Decided after Step 15: on by default in the
    pipeline (see "Default look" below).
  - **Speed:** no grain (`--no-grain`; at Step 14 also `--preview`), binned 4 × 4: ~10 s per photo.
    Grain on MLX: ~38 s per MP at 4.46 µm/px (lattice 32), so ~30 min for a full 48 MP
    frame. Time per frame is set by film area (crystal count), so binning barely helps
    (4 × 4: ~250 s/MP × 3 MP).
  - **Known limitations (for Step 15):**
    - the 32 × 32 lattice cap is coarser than the resolving pitch (0.068 µm) above
      ~2 µm/px, which inflates grain;
    - spectra are formed from pixel-mean dye amounts;
    - no print grain or print MTF;
    - colour grain needs a statistical preview like the B&W one (done in Step 15).
- **Colour speed and preview (Step 15, 2026-12-19):** the three-layer statistical preview
  in `filmsim/preview.py` (`render_colour.render(backend="preview", lattice=None)`), strip
  threads in `pipeline_colour.develop`, and a disk cache for the upsampling tables.
  Checked by `scripts/preview_colour.py` (writes `docs/images/step15_preview_grain.png`)
  and timed by `scripts/bench_colour_5219.py`.
  - **Preview model:** each layer is the Step 8 preview: exact mean T plus log-normal
    noise with that layer's exact pixel covariance (`model.transmittance_covariance`
    already handles coverage sublayers and fog grains). Layers are independent and use
    `layer_seed(seed, k)`; dye amounts follow `render_colour` (−log10 T minus the
    fog-grain amounts).
  - **Box pixels (decided):** the colour preview uses pixels that average T over their
    whole square, the lattice's L → ∞ limit (`preview.box_weights`), not the full
    renderer's capped 32 × 32 lattice, which doesn't resolve the smallest dye clouds.
    So the preview is the analytic answer, and at full-frame pixel sizes the full
    render's grain is a little coarser than the preview's (G/R +0–9% pixel σ at 4.46 µm).
    - Cov(m, n) = Σ_i C(d_i) W[m, n, i]: the polar inner integral of the box's
      autocorrelation is geometry only, computed once per pixel size. The distance grid
      is quadratic, d = reach (i/1200)², within 0.01% of a 12 001-point uniform grid.
    - On 5222 the box is within 0.06% of L = 96 in variance.
    - The reach is cut where it holds all but 0.1% of ∫ |C| 2πd (`box_reach_um`):
      B 6.9, G 23.0, R 3.0 µm, against the hard bound of 12 / 35 / 5 µm. The variance
      changes by ≤ 0.5%. Kernel rings with < 1e-4 of Σκ² are dropped (`crop_kernels`), so
      the kernels are 3 × 3 (B, R) and 5 × 5 (G) at 4.46 µm/px, and 3 × 3 at 17.9 µm/px.
    - The floor that the lattice preview takes from lattice² is 1e-30 for box pixels.
  - **Tables:** 131 log-E nodes per layer, about 0.3–1 s per layer, cached per (stock,
    time, pixel size, lattice) for the session (`preview._SHARED`; stocks are frozen and
    hashable).
  - **Validation:**
    - at 2 µm/px against MLX at a resolving lattice (L = 30, 0.067 µm): pixel variance
      within 2% per layer; 48 µm granularity preview / model 0.98–1.00 and MLX / model
      0.97–1.02 over log E −3.5…+0.25;
    - the preview's ~1% low granularity is the pixelised measuring disc
      (`measure.disc_kernel`), whose own value for box pixels is 0.987–0.996 of the
      continuous analytic value. The kernel-realised covariance (κ ⊛ κ through the
      log-normal) matches the target within ±1.3%;
    - at 4.46 µm/px, pixel σ of the preview is within 0.3% of the exact box value;
    - Status M channel granularity (per-pixel spectra from pixel-mean dyes, as in MLX)
      tracks MLX within ~3.5%;
    - GPU test `test_colour_preview_matches_mlx_grain`; CPU tests in
      `tests/test_preview.py` (box = lattice limit, per-layer mean and variance, layer
      independence) and `tests/test_print.py` (strips, crops and seeds through the
      pipeline).
  - **Pipeline:** `develop(grain="full" | "preview" | "none")` (True / False still mean
    full / none). `develop.py --stock 5219 --preview` = statistical grain binned 4 × 4;
    `--no-grain` = mean dyes; output names `_preview` / `_nograin`. Preview strips need no
    crystal margin. `ColourReport.stage_seconds` holds per-stage times.
  - **Strip threads:** without MLX, strips run in a `ThreadPoolExecutor`
    (`pipeline.PIPELINE_THREADS` = 4). The print/scan lookup tables are built before the
    strips start (otherwise each thread built its own). Output doesn't depend on
    scheduling (tests).
  - **Upsampling disk cache:** `upsample.for_blackbody` stores each fitted table in
    `~/.cache/film-sim` (or `$FILMSIM_CACHE_DIR`; `0` turns it off). The key hashes the
    illuminant, wavelengths, CMFs, grid and `upsample.py` itself, so any code change
    refits. Loaded tables are bit-identical (test). This saves ~4.5 s per CLI run.
  - **Timings (48.8 MP ProRAW, `scripts/bench_colour_5219.py`, the user's look:
    `--no-remjet --halation-strength 4 --interlayer kodak`), wall seconds in-process
    after a warm-up, excluding RAW decode (2.4 s) and imports (0.7 s):**

    | Mode | Pixels | Time | Peak memory |
    |---|---|---|---|
    | `--preview` (bin 4) | 2016 × 1512 | 6.3 s | 2.8 GB |
    | `--preview --grade` (bin 4) | 2016 × 1512 | 4.3 s | 2.8 GB |
    | `--no-grain` (bin 1) | 8064 × 6048 | 37 s (73 s before threads) | 4.0 GB |
    | `--preview --bin 1` | 8064 × 6048 | 51 s (97 s before threads) | 4.1 GB |
    | full grain (bin 1) | 8064 × 6048 | ~32 min projected (40 s/MP on MLX) | — |

    - End to end from the shell, `--preview` takes 10–12 s per 48 MP photo and 5–6 s per
      12 MP photo once the cache is warm (cold: 10–16 s).
    - At bin 1 the effects (spreads + interlayer + halation lookups: 67 s summed over
      threads) and the print (31 s summed) dominate; the preview grain is 48 s summed.
    - Full grain is unchanged from Step 14: time is set by film area (crystal count), so
      binning barely helps.
  - **Default look (decided 2026-12-19, user's choice):** `pipeline_colour.DEFAULT_LOOK` =
    Kodak-gap interlayer preset, rem-jet removed, halation × 4: the look the user chose
    for the photo batches. `develop()` without a process and `develop.py --stock 5219`
    use it (`default_process()`); output is byte-identical to the earlier
    `--no-remjet --halation-strength 4 --interlayer kodak` runs. Plain 5219 as Kodak sells
    it: `make_process()` or `--remjet --halation-strength 1 --interlayer off`. The Step
    13–14 checkpoints and figures use the plain process. Halation × 4 is outside anything
    measured (Kodak publishes no halation data); it is a look, not a fit.
  - **Not matched:** as in Step 8, only the first two moments of each layer's pixel
    transmittance; per-pixel skew isn't. Spectra are still formed from pixel-mean dye
    amounts; there is still no print grain or print MTF.
- **VISION3 250D 5207 (Step 16, 2026-12-19):** `scripts/digitize_5207.py` →
  `data/vision3_5207/`; `scripts/digitize_wratten80.py` → `data/filters/wratten_80_series.csv`;
  `filmsim/stocks.py`; `develop.py --stock 5207`; tests in `tests/test_stocks.py` and
  `tests/test_5207.py`.
  - **Stock registry (decided):** `stocks.NEGATIVES` maps a product code to its data
    directory, **reference light** and EI (5219: 3200 K, EI 500; 5207: 5500 K, EI 250),
    plus the check rating (5219: 5500 K + 85 at EI 320; 5207: 3200 K + 80A at EI 64).
    Layer exposures are in **reference-equivalent lux-s** (Step 10's 3200 K units
    generalized), so a grey under the stock's own reference light exposes every layer at
    its photopic exposure. `ColourStock.film`, `Printer.film` and the `film=` arguments
    (default "5219") carry the code through layers, colour, fit, effects, print and
    pipeline; `ei` / `cct_k` default to the stock's own. 5219 output is unchanged.
  - **Scripts generalized:** `fit_stock_colour.py`, `mtf_colour.py`,
    `step_wedge_colour.py`, `preview_colour.py` and `check_overlay_colour.py` take
    `--film` (the 5219 names are gone). Printer timing "lad" replaces "3200k" (still
    accepted).
  - **Digitizing:** same template as 5219. New tricks: X-shaped flank crossings traced
    row-wise above and below the merge and interpolated across it; the dashed granularity
    curves read as the centres of isolated dashes; letters removed as small components
    after grid removal. The 80A is read from the vector PDF's stroked path (a rotated
    page). All five overlays match.
  - **Data findings:** the midscale neutral is again a total density
    (1.014 × D-min + dyes, 0.009 D RMS). D-min from Kodak's spectrum reads
    0.849 / 0.551 / 0.211 Status M vs. the curves' 0.844 / 0.577 / 0.175: R is 0.036 too
    high and fog ≥ 0 can't remove it (recorded, not fixed).
  - **Speed checkpoint:** 3200 K + 80A predicts EI 67.7 vs. Kodak's 64 (+0.08 stop,
    pass). The 80A passes −1.84 stops photopically at 3200 K. Unfiltered 3200 K on 5207:
    B −1.36, G −0.17, R +0.57 stops; behind the 80A −1.93 / −1.84 / −1.80.
  - **Fit** (`fit_stock_colour.py --film 5207`, stages 46 / 95 / 29 evaluations):
    tone worst B 0.022, G 0.015, R 0.041 D (target 0.05); granularity RMS / worst
    B 5.2 / 9.0%, G 3.8 / 8.0%, R 5.5 / 15.3%, axis offset log E = rel − 3.645. Midscale
    neutral 0.036 D RMS (floor 0.009; R's D-min offset shows here). Model D-min
    0.856 / 0.572 / 0.216; fog-grain dye B 0.199, G 0.011, R 0.063.
  - **MTF** (`mtf_fit.json`): RMS B 1.5, G 1.4, R 1.1%. Unlike 5219, R is the least
    sharp layer (scatter σ 2.68 / 7.8 µm).
  - **Rendered checks (MLX):** wedge χ² = 38.8 / 51 (p = 0.90), wrong models rejected
    (χ² ≥ 2e4); 48 µm layer granularity at lattice 37 (0.054 µm) χ² 12.8 / 15, mean
    −1.3% (−3.7…+1.2%). In `preview_colour.py`'s smaller MLX patches: 0.94–1.01 of the
    model (R at log E −1.6 is the low one). Preview 48 µm granularity / model 0.984–0.999;
    preview pixel σ at 4.46 µm within 0.3% of the exact box value; MLX at the capped
    32 × 32 lattice is −6…+20% off it (`docs/images/preview_grain_5207.png`).
  - **Effects:** Kodak's balance gaps on 5207 are B +0.04 (after the UV cut), G −0.15,
    R −0.16 log E, so the Kodak-gap preset inhibits only blue (0.25; on 5219 B 0.66,
    G 0.24): the default look saturates 250D less than 500T. Halation priors as 5219.
  - **Printing:** LAD lights [1.859, 2.010, 1.917]. From LAD: 3200 K −7.6 / −1.6 / +3.0
    points, 3200 K + 80A +0.3 / +0.8 / +1.0, 6500 K +1.5 / +0.3 / −0.7. The grey scale
    drifts warm above grey (C* ≈ 5 at +1…+2 stops) from 2383's toe, as on 5219.
  - **Photos:** `--stock 5207 --preview` takes 8–19 s per photo (default look); 250D
    prints slightly cooler and less saturated than 500T
    (`docs/images/step16_5219_vs_5207.jpg`).
