# Film Simulation Prototype — Plan

## Goal

Build a physics-based film simulation that develops RAW photos the way real film would,
calibrated against published Kodak datasheets. The prototype is a command-line Python
tool for Apple Silicon. A native Swift + Metal app comes later and reuses the prototype's
Metal kernels.

**First target stock:** EASTMAN DOUBLE-X Negative Film 5222 (black and white).
**Later target stocks:** KODAK VISION3 500T 5219 (color negative), printed to
KODAK VISION Color Print Film 2383.

## Ground rules

1. **Physical units everywhere.** Grain sizes in micrometers, film dimensions in
   millimeters (a 35mm still frame is 36 × 24 mm), exposure in lux-seconds, density as
   log10 opacity. Convert to pixels only at the render step.
2. **Deterministic.** All randomness comes from seeded, hash-based generators. The same
   input, parameters, and seed must always produce the same output.
3. **Two implementations of the renderer.** A slow NumPy reference (small crops only,
   written for clarity) and a fast MLX version using `mx.fast.metal_kernel`. The MLX
   version is tested against the reference.
4. **Every fitted number has a source.** Datasheet values live in `data/` with a note
   of which publication, page, and graph they came from.
5. **Development conditions are part of the stock.** A fit is only valid for the
   developer, time, and temperature the datasheet was measured under.

## Tech stack

- Python 3 in a virtual environment
- `mlx` — GPU kernels (Metal) on Apple Silicon
- `numpy`, `scipy` — reference renderer, analytic model, curve fitting
- `rawpy` — RAW decoding to linear sensor data
- `matplotlib` — plots for calibration checks
- `tifffile` (or `imageio`) — 16-bit TIFF output
- `pytest` — tests

## Project layout

```
film-sim/
  PLAN.md
  CLAUDE.md
  datasheets/          # Kodak PDFs (gitignored)
  raw/                 # test RAW files (gitignored)
  data/
    double_x_5222/     # digitized curves as CSV + source notes
  filmsim/
    model.py           # analytic exposure/density model
    fit.py             # fitting to datasheet curves
    grains.py          # hashed grain generation
    render_ref.py      # NumPy reference renderer
    render_mlx.py      # MLX Metal renderer
    pipeline.py        # RAW → exposure → develop → scan
    measure.py         # density, granularity, MTF measurement
  tests/
  notebooks/           # calibration plots
  develop.py           # CLI entry point
```

`raw/` and `datasheets/` go in `.gitignore`. Digitized CSV data is committed.

## GitHub and portfolio

The repo is public and doubles as a portfolio project, so it should be easy for a
reviewer to understand in two minutes.

- **README:** what the project does, a before/after image at the top, a short
  explanation of the physics pipeline, and a "Results" section with calibration plots
  (fitted curve vs. Kodak datasheet, granularity, MTF). Update it at each checkpoint.
- **Datasheets:** link to Kodak's PDFs in the README instead of committing them. Each
  digitized CSV names its source publication.
- **Images:** only commit photos you took yourself. Store small JPEG previews in
  `docs/images/`; keep full RAW files out of the repo.
- **Tests and CI:** GitHub Actions runs the NumPy reference and analytic-model tests
  on every push. MLX/GPU tests run locally only.
- **Commits:** one logical change per commit with a clear message, so the history
  shows the project's progression step by step.
- **License:** add one (e.g., MIT) so others can see how they're allowed to use it.

---

## Steps

Each step ends with a checkpoint. Don't start the next step until the current one passes.

### Step 1 — Collect datasheet data

From the Double-X 5222 technical data sheet (KODAK Publication H-1-5222), extract:

- Characteristic curve (density vs. log exposure in lux-seconds)
- Diffuse RMS granularity and how it was measured (aperture size, reference density)
- Modulation transfer function (MTF) curve
- Spectral sensitivity curve
- Processing conditions the curves were generated under (developer, temperature, gamma)

Digitize each curve to CSV with WebPlotDigitizer or by reading the graph, then plot each
CSV over a screenshot of the original graph to check it.

**Checkpoint:** every curve plotted over its original with no visible mismatch;
processing conditions recorded in `data/double_x_5222/README.md`.

### Step 2 — Analytic tone model

Define the exposure model:

- Grains are randomly placed (Poisson process) with a size distribution (start with
  log-normal) and an areal density.
- Absorbed photons per grain = exposure × grain projected area × quantum efficiency,
  drawn from a Poisson distribution.
- A grain becomes developable above a threshold of absorbed photons, with per-grain
  variation in threshold.
- Developed grains have their own size (larger than the crystal) and opacity.
- Base + fog density is a separate parameter.

Derive the expected density as a closed-form or fast numerical function of exposure,
using the Boolean-model coverage formula. Fit the parameters to the digitized
characteristic curve with `scipy.optimize`.

**Checkpoint:** fitted curve plotted over the datasheet curve, matching across the full
range including toe and shoulder. Provisional target: density error ≤ 0.05 everywhere
(adjust once we see what digitizing precision allows).

### Step 3 — NumPy reference renderer

- Hash-based grain generation per grid cell: position, crystal size, sensitivity,
  developed size, all derived from the cell coordinates and a global seed.
- Exposure step using the Step 2 model.
- Newson-style Monte Carlo rendering: for each output pixel, sample points within a
  filter footprint and test for coverage by developed grains.
- Output: transmittance and density maps.

Small crops only (e.g., 256 × 256 pixels). Correctness over speed.

**Checkpoint:** renders a visibly grainy uniform patch; same seed gives identical output.

### Step 4 — Agreement test

Render a virtual step wedge (a series of uniform patches at increasing exposures) with
the reference renderer. Measure each patch's mean density.

**Checkpoint:** measured densities match the Step 2 analytic prediction within
Monte Carlo noise. This validates both the formula and the renderer. Add as a pytest.

### Step 5 — MLX renderer

Port the reference renderer to MLX Metal kernels. Keep the same hashing so both
implementations generate identical grains.

**Checkpoint:** MLX output matches the NumPy reference on test crops (pixel-level within
floating-point tolerance, or statistically identical if sampling differs). Add as a
pytest that runs locally (GPU tests can't run on GitHub-hosted CI).

### Step 6 — Full pipeline on real photos

- Load RAW with `rawpy` as linear, scene-referred data (no tone curve, no gamma).
- Convert to film exposure in lux-seconds using a documented anchor convention
  (e.g., 18% gray metered at the stock's exposure index maps to a defined exposure).
- Black and white spectral weighting: approximate the datasheet's spectral sensitivity
  curve with RGB weights for now.
- Develop with the MLX renderer.
- Basic scan stage: invert the negative with a simple scanner curve and export a
  16-bit TIFF.

Test with low-ISO, well-exposed RAW files first to keep sensor noise out of the grain.

**Checkpoint:** `python develop.py raw/photo.dng` produces a believable black-and-white
image; the anchor convention is written down in `CLAUDE.md`.

### Step 7 — Match granularity and MTF

- Granularity: measure RMS density fluctuation exactly as the datasheet defines it
  (for Double-X: diffuse, at net density 1.0, 48 µm aperture). Tune grain size
  distribution and developed grain size to match.
- MTF: render sine-wave test patterns, measure response vs. spatial frequency, and fit
  an emulsion light-scattering kernel to the datasheet curve.
- Re-check the Step 2 tone fit after tuning, since grain parameters affect both.

**Checkpoint:** granularity within ~10% of Kodak's value; MTF curve plotted over the
datasheet curve with a close match; tone curve still passes Step 2's target.

### Step 8 — Speed

Benchmark a full-resolution frame (e.g., 24 MP) end to end.

**Checkpoint:** provisional target under 10 seconds on this Mac. If it misses, profile
with Xcode's Metal tools before optimizing. Also add a fast low-resolution preview mode.

---

## Later phases (not in the prototype)

### Color (VISION3 500T 5219)

- Three emulsion layers with per-layer characteristic curves and spectral sensitivities.
- Spectral upsampling of camera RGB (Jakob & Hanika 2019) to drive layer exposure.
- Dye clouds with datasheet spectral dye densities, including unwanted absorptions.
- Interlayer coupling (development inhibition between layers), tuned against real
  test shots since Kodak doesn't publish it.
- Halation: reflected light from the base re-exposing mainly the red-sensitive layer,
  with adjustable strength, radius, and falloff. Tuned against real CineStill photos.
- Note: newer 5219 datasheets describe an anti-halation undercoat replacing remjet;
  older ones describe remjet backing. CineStill is based on the remjet version, so
  keep track of which revision each dataset comes from.

### Output stage

- Scanner simulation, and/or printing onto VISION Color Print Film 2383 using its
  own datasheet (repeats exposure and development with the print stock's data).

### Validation against real film

- Shoot a ColorChecker (and real scenes) on actual film and digitally under the same
  light; compare simulated vs. real scans patch by patch.

### Native app (Swift + SwiftUI + Metal)

- RAW via Core Image `CIRAWFilter` (including Apple ProRAW).
- Reuse the MLX Metal kernels.
- Film stock editor, presets, push/pull, batch processing, grain microscope,
  16/32-bit TIFF and EXR export.

---

## Known limits

- Colors the camera sensor can't distinguish can't be recovered, so some film color
  rendering is approximated.
- Highlights clipped in the RAW file stay clipped; film's long shoulder can't be
  reproduced beyond the sensor's range.
- Datasheet curves are representative of production film, not exact for any one roll.

## Open decisions

- Exact RAW-to-lux-seconds anchor convention (Step 6).
- Grain size distribution shape (log-normal is the starting assumption).
- Speed target, once the Mac's chip is known.
