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
filmsim/model.py      analytic exposure/density model
filmsim/fit.py        fitting to datasheet curves
filmsim/grains.py     hashed grain generation
filmsim/render_ref.py NumPy reference renderer
filmsim/render_mlx.py MLX Metal renderer
filmsim/pipeline.py   RAW → exposure → develop → scan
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

## Conventions to record here as they're decided

- RAW → lux-seconds anchor convention (Step 6): _not yet decided_.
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
