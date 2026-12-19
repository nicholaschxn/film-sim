# film-sim

A physics-based film simulation that develops RAW photos the way real film would,
calibrated against published Kodak datasheets. Built for Apple Silicon with
[MLX](https://github.com/ml-explore/mlx) Metal kernels.

> **Status:** the black-and-white prototype (Double-X 5222, Steps 1–8) is complete; the
> colour phase (VISION3 500T 5219 printed on VISION 2383, Steps 9–15) is complete, and
> VISION3 250D 5207 (Step 16) is added on the same pipeline, awaiting checkpoint review.
> Done so far:
> - the datasheet curves are digitized (Step 1);
> - an analytic grain model reproduces all five development curves within 0.016 D
>   (Step 2);
> - a NumPy reference renderer draws the individual grains (Step 3);
> - the renderer's step-wedge densities match the analytic model within Monte Carlo
>   noise (Step 4);
> - a Metal GPU renderer (MLX) reproduces the reference grain for grain (Step 5);
> - `develop.py` turns a RAW photo into a developed, scanned black-and-white image
>   (Step 6);
> - grain and sharpness match Kodak's published RMS granularity and MTF (Step 7);
> - speed: a full exact render is 1.8× faster, and a statistical preview develops a
>   frame in about 5 s. The 10 s target is met by the preview only (Step 8);
> - the 5219 and 2383 datasheet curves (characteristic curves, granularity, MTF,
>   spectral sensitivity, dye densities) are digitized and checked (Step 9);
> - camera colours are turned into spectra and exposed onto the three colour layers;
>   Kodak's daylight speed (EI 320 behind a No. 85 filter) is predicted from its
>   tungsten speed within 0.1 stop (Step 10);
> - each colour layer's grains form dyes; the R/G/B densities computed from Kodak's dye
>   spectra match all three characteristic curves (Step 11);
> - the colour grain is rendered dye cloud by dye cloud on the GPU; it matches Kodak's
>   curves within 0.022 D, its R/G/B granularity within 3–6% RMS, and its MTF
>   (Step 12);
> - halation (the red glow of CineStill-style film without its rem-jet backing) and
>   interlayer effects between the colour layers, as adjustable physical models; the
>   defaults leave Kodak's curves unchanged (Step 13);
> - `develop.py --stock 5219` exposes a RAW photo onto the colour negative and prints it
>   on 2383 for a projector-style image; a grey card prints neutral at Kodak's aim
>   density (Step 14);
> - a statistical colour-grain preview develops a 48 MP photo in about 10 s with the
>   model's exact grain statistics; full renders are timed stage by stage (Step 15);
> - `develop.py --stock 5207` develops on VISION3 250D, digitized and fitted the same way;
>   its tungsten speed behind an 80A filter (EI 64) is predicted within 0.1 stop
>   (Step 16).
>
> See [PLAN.md](PLAN.md) for the full roadmap.

## How it works

1. **RAW → exposure.** Decode the RAW file to linear sensor data and convert it to
   film exposure in lux-seconds. The film's spectral sensitivity weights the colours,
   and an averaging light meter set to the film's speed (EI 250) sets the exposure.
2. **Exposure → latent image.** Silver-halide grains are scattered randomly with a
   size distribution; each absorbs a Poisson-distributed number of photons and
   becomes developable above a threshold.
3. **Development.** Developed grains are rendered with a Monte Carlo coverage model,
   giving density in real physical units (µm grains on a 36 mm-wide frame).
4. **Scan.** The negative is inverted with a simple scanner curve and exported as a
   16-bit TIFF (and optionally a JPEG).

The model is fitted to Kodak's published characteristic curve, granularity, and MTF,
so the tone and grain come from the film's data rather than hand-tuned looks.

**First stock:** EASTMAN DOUBLE-X Negative Film 5222 (black and white).
**Colour:** KODAK VISION3 500T 5219 and VISION3 250D 5207, printed to VISION Color Print
Film 2383.

## Results

### Tone curve: model vs. Kodak datasheet

![Fitted characteristic curves for Double-X 5222 at five development times](docs/images/tone_fit_5222.png)

The plot compares the analytic grain model with Kodak's published characteristic
curves for five development times in D-96. The model has two crystal populations,
each with Poisson photon absorption, a per-grain development threshold, and
Boolean-model grain coverage. The worst error across all five curves is 0.016 density
units, about two pixels on Kodak's graph. Details are in
[`data/double_x_5222/README.md`](data/double_x_5222/README.md).

### Grain: reference renderer

![Uniform exposures rendered at three magnifications](docs/images/grain_patches_5222.png)

The panels show uniform exposures rendered by the NumPy reference renderer at three
magnifications. Every crystal comes from a deterministic hash of its position on the
film, so the same seed always gives the same grain and adjacent tiles join
seamlessly. At 0.1 µm per pixel you can see individual developed grains overlapping.
At 6 µm per pixel (a 24 MP full frame) they average into film grain. Each patch's
mean density matches the analytic model, within about 0.001 at 6 µm/px.

### Renderer vs. analytic model

![Rendered step wedge vs. analytic model](docs/images/step_wedge_5222.png)

The plot shows a virtual 21-step wedge at five development times: 105 patches, each
rendered grain by grain with its own seed. Measured densities agree with the
closed-form model within Monte Carlo noise (χ² = 95 for 105 patches; typical
uncertainty 0.003 D). The same renders reject a model with thresholds off by 3%, one
without Poisson photon noise, and one with base + fog off by 0.005 D. This validates
the renderer and the formula against each other.

### Grain and sharpness vs. Kodak

![MTF: datasheet, fitted spread and rendered sine waves](docs/images/mtf_5222.png)

**Granularity.** Kodak specifies Double-X as RMS granularity 14: the standard
deviation of density, × 1000, read through a 48 µm aperture at net density 1.0.
The grain model gives this number exactly by integrating the covariance between pairs
of points in the grain pattern; no simulation is needed. The renderer measures the
same thing on rendered grain and agrees within its 0.3% uncertainty. The first-guess crystal
sizes gave 21, too coarse. Shrinking every crystal by a factor of 0.68 gives exactly
14. The tone curve is unaffected, because the fit simply uses more, smaller crystals.

**Sharpness (MTF).** Two effects in the emulsion shape how fine a detail the film
records:
- *light scattering*: a 2–7 µm blur that removes fine detail;
- *adjacency effects during development*: these boost mid-size detail to 124% near
  5 cycles/mm.

Both are fitted to Kodak's curve (1.8% RMS) and applied to the exposure before the
grains develop. Sine-wave test patterns, rendered grain by grain and measured the way
Kodak measures film, land on the curve (red points).

### GPU renderer

[`filmsim/render_mlx.py`](filmsim/render_mlx.py) is a single Metal kernel (via
`mx.fast.metal_kernel`) that generates the same hashed crystals as the NumPy
reference and samples the same points.
- **Match:** across 38,400 test pixels, including crops about 36 mm into the frame,
  all but 5 are identical. Those 5 each differ by a single sample point, from float32
  rounding at a grain's edge.
- **Large pixels:** each pixel is sampled on a regular sub-pixel grid at 0.2 µm pitch.
  This converges far faster than random Monte Carlo points.
- **Speed:** a 48 MP frame takes about 3 minutes on an M1, hundreds of times faster than the
  reference (see [Speed](#speed-and-preview)).

### Speed and preview

Timings on a fanless MacBook Air M1 (8 GB), a 48.8 MP iPhone ProRAW frame, end to end
including the RAW decode:

| Mode | Time | Grain |
|---|---|---|
| exact, full resolution | 173 s (was 305 s at Step 7) | every crystal |
| `--preview --bin 1`, full resolution | 15 s | statistical |
| `--preview` (binned 4 × 4, 2016 × 1512) | 5–6 s | statistical |

- **Exact render:** a cheaper photon test and tighter cell bounds give a 1.8× speedup,
  and the output is bit-identical to Step 7's. The test uses a Peizer–Pratt normal
  approximation, with the exact incomplete gamma whenever the answer is within its
  error bound. The frame still means about 7 × 10⁹ crystals, and the time depends on
  film area more than on pixel count. Getting under 10 s would need a restructured
  kernel, which the plan says to profile with Xcode's Metal tools first.
- **Preview** ([`filmsim/preview.py`](filmsim/preview.py)): instead of placing
  crystals, each pixel gets the model's exact mean density plus grain noise with the
  exact pixel covariance of the full renderer, computed from the Boolean model.
  Against full renders, pixel variance agrees within 0.3% and granularity through
  Kodak's 48 µm aperture within 1%.
  - Only mean and covariance are matched. Full renders have slightly skewed pixel
    densities, which the preview lacks, so its grain looks a little softer at 100%.

![The same 100% crop: exact render (left), statistical preview (right)](docs/images/step8_preview_vs_full.jpg)

### Real photos

![Four RAW photos developed on simulated Double-X 5222](docs/images/step6_examples.jpg)

Four iPhone ProRAW photos, developed for 6½ min at the datasheet's speed of EI 250,
each exposure set by the simulated averaging meter:

```bash
python develop.py raw/photo.dng --jpeg
```

Each frame is 36 mm wide on the film, so 4.5–9 µm per pixel, and every pixel is built
from individually rendered silver grains. A 48 MP frame takes about 3 minutes on an M1;
`--preview` takes about 5 s.

![100% crop showing the grain](docs/images/step6_grain_crop.jpg)

A 100% crop. Grain strength matches Kodak's published granularity, and sharpness
follows its MTF (see below). Exposures above the datasheet's highest point
(3.5 stops over metered grey) use the model's extrapolated shoulder. `develop.py`
reports how much of each photo that affects: 0–1% for these four.

Options:
- `--ev` exposure offset in stops;
- `--time` development time (4, 5, 6½, 9 or 12 min);
- `--preview` statistical grain in seconds (binned 4 × 4 unless `--bin` is given);
- `--bin 4` renders every crystal at a quarter of the resolution;
- `--crop x,y,w,h` renders a region with exactly the grains of the full frame;
- `--seed` picks a different piece of film.

### Colour: from camera RGB to three film layers

![VISION3 500T layer sensitivities, a cross-check of two datasheet graphs, and layer exposure under three lights](docs/images/step10_spectral_exposure.png)

Colour film has three layers, sensitive to blue, green and red light. To expose them,
each pixel's colour becomes a smooth spectrum: the reflectance of
[Jakob & Hanika (2019)](https://rgl.epfl.ch/publications/Jakob2019Spectral) that
reproduces the camera's colour exactly, lit by the scene's light. That spectrum is
weighted by each layer's sensitivity from Kodak's datasheet (A).

- **Speed (C).** Kodak rates VISION3 500T at EI 500 under 3200 K tungsten and at EI 320
  in daylight behind an orange No. 85 filter. Starting from the 500 alone, the layer
  sensitivities and the No. 85's measured spectrum predict EI 303 in daylight, 0.08 stop
  from Kodak's 320. Without the filter, daylight overexposes the blue layer by 1.4 stops,
  which is the blue cast of tungsten film used outdoors.
- **Cross-check (B).** Kodak's spectral-sensitivity graph also predicts where each layer
  leaves base density under 3200 K. The green and red layers agree with the measured
  curves within 0.07 log E. The blue layer reads 0.2 log E faster, probably because of
  interlayer effects between narrow-band and white-light exposures. The simulation
  measures layer exposure relative to 3200 K light, so this gap does not move its
  colour balance.

### Colour: from grains to dyes

![VISION3 500T: three layers fitted jointly to Kodak's curves and granularity, and the midscale neutral spectrum](docs/images/step12_colour_stock.png)

Each colour layer uses the same grain model as the black-and-white film. A developed
grain forms a cloud of dye instead of silver: yellow in the blue-sensitive layer,
magenta in the green, cyan in the red. The film's colour at any exposure is its spectral
density: the orange base-and-mask (D-min) plus each dye's spectrum times its amount,
using Kodak's measured dye curves.

The R/G/B densities are not assumed. They are computed from that spectrum with ISO
Status M, the densitometer response Kodak measures with, from the public ANSI copy of
ISO 5-3. Each dye also absorbs outside its own band (magenta takes some blue, cyan some
green), so all three layers are fitted together, to the curves and to the grain at once.
- **Curves (A, B).** All three characteristic curves match within 0.022 density, from
  base to the top of Kodak's graph. The target was 0.05.
- **Grain (C).** Kodak's colour granularity rises through the toe and then *falls* as
  the film gets denser. Dye clouds that simply pile up can't do that: their noise only
  grows with density. Real colour couplers run out where clouds overlap, so each layer
  is modelled as two sublayers (fast/coarse and slow/fine) whose clouds cover the film
  rather than stack. A few fast crystals develop without exposure (fog), which gives the
  grain Kodak shows at D-min. The three channels match Kodak's granularity within
  3–6% RMS. The model computes the grain the way a densitometer sees it: through the
  Status M filters, point by point, rather than by a linear approximation that
  overstates dense dye clouds by up to 12%.
- **Spectrum (D).** At mid-scale the model's full spectrum matches Kodak's published
  midscale neutral within 0.013 density RMS, close to the best any mix of these three
  dyes can reach (0.010).

### Colour: three-layer grain renderer

![MTF of the three 5219 layers: datasheet, fitted spread and rendered sine waves](docs/images/mtf_5219.png)

Both renderers (NumPy and GPU) draw each colour layer's dye clouds crystal by crystal,
with the same hashed grains, and the GPU matches the reference pixel for pixel.
- **Step wedge.** Rendered patches across the whole curve match the analytic dye
  densities: χ² = 39 for 51 patches. The same renders reject stacking dye clouds, no fog
  grains and thresholds 3% off.
- **Grain.** Rendered granularity matches the analytic model, which was fitted to
  Kodak, within its 2% noise. The dye clouds are tiny (0.28 µm across in the red
  layer), so the renderer has to sample 3× finer than for the black-and-white film to
  get it right.
- **Sharpness.** Each layer has its own scattering and adjacency, fitted to Kodak's
  R/G/B MTF curves within 2% RMS (red is the sharpest). Rendered sine waves land on the
  curves (white points).

### Colour: halation and interlayer effects

![Halation without rem-jet, and interlayer saturation, on a synthetic scene](docs/images/step13_effects.png)

Two effects Kodak doesn't publish, built from physics with adjustable, documented
priors:
- **Halation.** Light that gets through the emulsion reflects off the back of the film
  base and re-exposes it from behind. Past the critical angle the reflection is total,
  which draws a ring about 0.24 mm from a bright light. Kodak's rem-jet backing absorbs
  this light, and that is the default (A). Removing it, as CineStill does, gives the
  red-orange halos in B, D and E: the red layer sits at the bottom of the emulsion and
  catches most of the returning light.
- **Interlayer effects.** Where one colour layer develops, it releases chemicals that
  slow the others. The datasheet curves are measured with grey light and already
  include this, so the model only acts on colours: it leaves greys exactly unchanged
  and makes colours more saturated (C, F). Its strength can be estimated from a
  mismatch between two of Kodak's graphs (narrow-band vs. white-light speed): strong
  inhibition of blue, moderate of green, none of red. It is off by default.

### Colour: printing on 2383

![Four photos printed on simulated 2383: defaults, interlayer preset, and a simple scan](docs/images/step14_prints.jpg)

```bash
python develop.py raw/photo.dng --stock 5219 --preview --jpeg   # statistical grain, binned 4 x 4: ~10 s
python develop.py raw/photo.dng --stock 5219 --no-grain --jpeg  # mean dyes, full resolution: ~40 s
python develop.py raw/photo.dng --stock 5219 --jpeg             # every dye cloud: ~30 min at 48 MP
```

The colour negative isn't viewed directly. As in cinema, it is printed onto 2383
print film, and the print is projected:
- **Printer.** The negative's dyes filter a tungsten printer lamp, and that light
  exposes the print's three layers through 2383's own spectral sensitivity. Printer
  lights are set the way a lab sets them, from Kodak's LAD patch: an 18% grey card
  prints neutral at visual density 1.0. By default the print is timed to the scene's
  light, as a colour timer would. With `--one-light`, daylight prints blue on this
  tungsten film. `--print-points` trims the lights.
- **Print.** 2383's dye amounts come from an exact inversion of its Status A curves
  (ISO 5-3, transcribed from the public ANSI copy), so the print's tone needs no fit.
- **Projection.** The print is viewed under a xenon lamp and converted to the display,
  with the print's clear film as white. By default it's adapted for a screen in a normal
  room: shadows and mid-tones are softened the way a dark theatre makes them look
  (CIECAM02 dark → dim surround), and blacks stay black. `--flare` adds a projector's
  veiling flare, and `--view theatre` gives the bare print. Prints are still darker and
  more contrasty than scans: mid-grey lands at 14% of white rather than 18%. `--scan` gives a simple
  grey-balanced scan of the negative instead. `--grade` adds an automatic lab-scanner
  grade on top: levels from the photo and a gentle S-curve, the in-between look of
  stills photographers' VISION3 scans. It models the scanner operator, not the film.
- **Interlayer.** The middle row adds the interlayer preset: skies and colours come out
  noticeably richer. It is on by default since Step 15 (below).

![Rendered colour grain vs. mean dyes on a full-resolution crop](docs/images/step14_grain_crop.jpg)

![Step 14 checks: grey scale through negative and print, neutrality, 2383 curves and D-min](docs/images/step14_print.png)

- **Checks.** The LAD patch prints at visual density 1.000, exactly neutral (a). Greys
  print within C* 1.5 of neutral from the shadows up to mid-grey. Above it they drift
  warm, up to C* 5.7 at +2 stops (b). That drift persists even with a perfectly neutral
  negative, so it comes from the print's toe on Kodak's small 2383 graph: about 0.03 D,
  two pixels. It is recorded, not tuned away.
- **2383 data (c, d).** The curves are reproduced exactly. Kodak's "visual neutral" turns
  out to include the print's base density, which gives its D-min spectrum.

### Colour: speed and preview

![The same 100% crop: every dye cloud (left), statistical preview (middle), mean dyes (right)](docs/images/step15_grain_crops.jpg)

The colour preview gives each of the three layers the Step 8 treatment: the exact mean
dye density plus grain noise with that layer's exact pixel covariance, computed from the
same grain model. It doesn't place any dye clouds.
- **Exact pixels.** Preview pixels average the whole pixel area. The full renderer
  samples a 32 × 32 grid per pixel, which is too coarse for 5219's smallest dye clouds
  at full frame. So the preview is the model's own answer, and full renders come out
  up to ~9% grainier there.
- **Checks.** Through Kodak's 48 µm aperture, preview and every-crystal renders match the
  model within 1–3% in all three layers (a). Pixel noise at a 48 MP ProRAW pixel
  matches the model within 0.3% (b).

![Step 15 checks: 48 µm granularity and pixel noise, preview vs. every crystal vs. model](docs/images/step15_preview_grain.png)

Timings for a 48.8 MP ProRAW frame (fanless M1, in-process, without the 2.4 s RAW decode;
`scripts/bench_colour_5219.py`):

| Mode | Pixels | Time |
|---|---|---|
| `--preview` (binned 4 × 4) | 2016 × 1512 | 6 s (about 10 s from the shell) |
| `--no-grain`, full resolution | 8064 × 6048 | 37 s |
| `--preview --bin 1` | 8064 × 6048 | 51 s |
| every dye cloud, full resolution | 8064 × 6048 | ~32 min |

**Default look.** `--stock 5219` now defaults to the look chosen for the photos above:
the interlayer preset, the rem-jet backing removed (CineStill-style red halation) and
halation × 4. Kodak publishes no halation data, so × 4 is a look, not a fit. Plain 5219
as Kodak sells it is `--remjet --halation-strength 1 --interlayer off`.

Strips now run four at a time on the CPU, which halved the full-resolution times. The
fitted RGB-to-spectrum tables are cached on disk, which saves about 5 s per run. A full
render is still set by the number of dye clouds on the film (about 40 s per MP on the GPU).

### Colour: VISION3 250D 5207

![The same six photos on VISION3 500T 5219 (top) and VISION3 250D 5207 (bottom), statistical-grain previews](docs/images/step16_5219_vs_5207.jpg)

```bash
python develop.py raw/photo.dng --stock 5207 --preview --jpeg   # daylight stock, EI 250
python develop.py raw/photo.dng --stock 5207 --filter 80A --ei 64 --preview --jpeg  # under tungsten
```

250D is Kodak's daylight stock. It went through the same steps as 5219: digitize the
datasheet, fit the three-layer grain model to its curves and granularity, fit its MTF,
and check the rendered grain against the model.
- **Each stock has its own reference light.** 5219 is rated with 3200 K light at EI 500,
  5207 with 5500 K daylight at EI 250. Layer exposures are measured in that light's
  lux-seconds, so a grey card under the stock's own light exposes all three layers
  equally. `filmsim/stocks.py` holds each stock's light, speed and data.
- **Speed check.** Kodak rates 5207 at EI 64 under 3200 K tungsten behind an 80A blue
  filter (read from Kodak's filter sheet). The model predicts EI 68 (+0.08 stop).
- **Fit.** Tone within 0.022 / 0.015 / 0.041 D (B/G/R; target 0.05), granularity within
  4–6% RMS (worst 15%, red at the toe edge, as on 5219), MTF within 1.5% RMS. The rendered step wedge matches the model within noise (χ² 39 / 51), and the
  preview matches the model's grain within 0.3–1.6%.
- **Differences from 500T.** Kodak's data imply weaker interlayer effects on 250D, so the
  default look's interlayer preset saturates it less. The photos come out slightly cooler
  and less saturated than on 500T. Unlike 5219, 250D's red layer is its least sharp.
- **Known gap.** Kodak's printed D-min spectrum reads 0.036 too dense in red against
  the curves' own D-min; it is recorded, not tuned away.

![250D checks: 48 µm granularity and pixel noise, preview vs. every crystal vs. model](docs/images/preview_grain_5207.png)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# optional, to re-digitize datasheets: pip install -r requirements-digitize.txt
pytest
```

Requires an Apple Silicon Mac for the MLX renderer.

## Data sources

Kodak's technical data sheets are not redistributed here; each digitized curve in
`data/` names its source publication. You can get them from Kodak:

- EASTMAN DOUBLE-X Negative Film 5222 / 7222: Kodak Publication H-1-5222
  (digitized in [`data/double_x_5222/`](data/double_x_5222/README.md))
- KODAK VISION3 500T Color Negative Film 5219 / 7219: Kodak Publication H-1-5219
  (digitized in [`data/vision3_5219/`](data/vision3_5219/README.md))
- KODAK VISION3 250D Color Negative Film 5207 / 7207: Kodak Publication H-1-5207
  (digitized in [`data/vision3_5207/`](data/vision3_5207/README.md))
- KODAK VISION Color Print Film 2383 / 3383: Kodak Publication H-1-2383
  (digitized in [`data/vision_2383/`](data/vision_2383/README.md))

- KODAK WRATTEN 2 No. 85-series and 80A filters: spectral transmittance sheets
  (read in [`data/filters/`](data/filters/README.md))
- ISO Status M and Status A densitometry: ANSI/ISO 5-3-1995, Tables 4 and 3, from the
  [public copy](https://law.resource.org/pub/us/cfr/ibr/001/aimm.it2.18.1996.pdf)
  (transcribed in [`data/densitometry/`](data/densitometry/README.md))

The four datasheets are the March 2022 editions. Each `data/` README records the measurement
conditions and what was hard to trace.

## License

[MIT](LICENSE)
