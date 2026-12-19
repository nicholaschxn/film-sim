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

## Colour phase (Steps 9–15)

Second stock: KODAK VISION3 500T 5219 colour negative (H-1-5219, March 2022), printed to
KODAK VISION Color Print Film 2383 (H-1-2383, March 2022). The same rules apply: steps
in order, each ending in a checkpoint. The prototype's machinery (Boolean grain model,
hashed grains, lattice renderer, spread, preview) is reused per emulsion layer.

Keep track of the datasheet revision. The March 2022 5219 sheet describes an acetate
base with **rem-jet backing** (older and newer sheets differ: some describe an
anti-halation undercoat instead). CineStill-style halation comes from removing rem-jet.

### Step 9 — Collect 5219 and 2383 datasheet data

From both datasheets, digitize: the R/G/B characteristic curves, diffuse RMS
granularity curves (R/G/B density and grain), MTF (R/G/B), spectral sensitivity of the
three layers, and spectral dye densities (C/M/Y peak-normalized, midscale or visual
neutral, and minimum density). Record the conditions: process (ECN-2 / ECP-2D),
illuminant, exposure time, densitometry (Status M / Status A), and the text values
(EI per light source, LAD aims).

**Checkpoint:** every curve plotted over its original with no visible mismatch;
conditions in `data/vision3_5219/README.md` and `data/vision_2383/README.md`.

### Step 10 — Spectral exposure

Turn the camera's linear RGB into spectra and the spectra into exposure of the three
layers. Use spectral upsampling of camera RGB (Jakob & Hanika 2019) for reflectance-like
colours times the scene illuminant, then integrate against each layer's spectral
sensitivity. Anchor exposure like Step 6 (averaging meter, EI 500 at 3200 K).

**Checkpoint:** upsampled spectra reproduce the camera XYZ within rounding; a neutral
under 3200 K exposes the layers in the datasheet's balance; Kodak's EI 500 (3200 K)
vs. EI 320 (5500 K + 85 filter) is reproduced within 1/3 stop.

### Step 11 — Colour tone model

Each layer gets the Boolean grain model of Step 2 (populations, Poisson absorption,
thresholds), but developed grains form dye clouds with the datasheet's spectral dye
densities, including unwanted absorptions and the coloured-coupler mask (minimum
density). Status M densities are computed from the dye spectra, not assumed.

**Checkpoint:** the R/G/B characteristic curves fitted within 0.05 D (provisional) from
toe to shoulder; the midscale neutral spectrum matches the datasheet's.

### Step 12 — Colour renderer

Three-layer grain rendering (NumPy reference and MLX) with dye clouds; per-layer
granularity and MTF calibrated as in Step 7.

**Checkpoint:** rendered step wedge matches the analytic model (Step 4 style); R/G/B
granularity within ~10% of Kodak's curves; MTF matches the R/G/B curves.

### Step 13 — Interlayer effects and halation

Development-inhibitor (DIR) coupling between layers, and halation: light reflected from
the base re-exposing mainly the red-sensitive layer, with strength, radius, and falloff.
Kodak publishes neither, so these are physical priors with adjustable parameters, off or
at rem-jet levels by default. Tune against real test shots and CineStill photos when
available.

**Checkpoint:** defaults leave the Step 11 curves within target; halation and interlayer
effects are visible, adjustable, and documented as unfitted.

### Step 14 — Print on 2383 (output stage)

Print the negative onto 2383: the negative's spectral transmittance under a printer
lamp (with printer-light trims) exposes the print's layers, which use the 2383 tone
model and dye spectra. The result is viewed under a xenon projector illuminant and
converted to the display. A simple scanner output (like Step 6) stays available.

**Checkpoint:** a neutral grey scale prints neutral; a LAD-density negative patch
prints at 1.0 visual density; `python develop.py raw/photo.dng --stock 5219` looks
believable.

### Step 15 — Colour speed and preview

Benchmark the colour pipeline and extend the statistical preview to three layers.

**Checkpoint:** a preview in seconds; full-render timing documented.

### Step 16 — Second colour negative: VISION3 250D 5207

KODAK VISION3 250D 5207 (H-1-5207, March 2022), daylight balanced, printed on 2383 like
5219. Repeat Steps 9–12 for it on the generalized pipeline: stocks are registered by
product code (`filmsim/stocks.py`), each with its **reference light** (the light its
characteristic curves were measured with: 3200 K for 5219, 5500 K for 5207). Layer
exposures are in reference-equivalent lux-s, and the meter anchor is Kodak's EI for that
light. Digitize the WRATTEN 2 80A camera filter (tungsten on 5207). Interlayer and
halation stay the Step 13 priors; the default look applies as on 5219.

**Checkpoint:** every 5207 curve plotted over its original with no visible mismatch;
EI 250 (5500 K) predicts Kodak's EI 64 (3200 K + 80A) within 1/3 stop; R/G/B curves
within 0.05 D, granularity within ~10%, MTF fitted; rendered wedge and preview agree with
the analytic model; `python develop.py raw/photo.dng --stock 5207` looks believable.

## Later phases (not in the prototype)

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
