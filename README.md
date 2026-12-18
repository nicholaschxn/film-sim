# film-sim

A physics-based film simulation that develops RAW photos the way real film would,
calibrated against published Kodak datasheets. Built for Apple Silicon with
[MLX](https://github.com/ml-explore/mlx) Metal kernels.

> **Status:** early prototype, at Step 5 of 8. Done so far:
> - the datasheet curves are digitized (Step 1);
> - an analytic grain model reproduces all five development curves within 0.016 D
>   (Step 2);
> - a NumPy reference renderer draws the individual grains (Step 3);
> - the renderer's step-wedge densities match the analytic model within Monte Carlo
>   noise (Step 4);
> - a Metal GPU renderer (MLX) reproduces the reference grain for grain (Step 5,
>   awaiting checkpoint review).
>
> See [PLAN.md](PLAN.md) for the full roadmap.

## How it works (planned)

1. **RAW → exposure.** Decode the RAW file to linear sensor data and convert it to
   film exposure in lux-seconds.
2. **Exposure → latent image.** Silver-halide grains are scattered randomly with a
   size distribution; each absorbs a Poisson-distributed number of photons and
   becomes developable above a threshold.
3. **Development.** Developed grains are rendered with a Monte Carlo coverage model,
   giving density in real physical units (µm grains on a 36 × 24 mm frame).
4. **Scan.** The negative is inverted and exported as a 16-bit TIFF.

The model is fitted to Kodak's published characteristic curve, granularity, and MTF,
so the tone and grain come from the film's data rather than hand-tuned looks.

**First stock:** EASTMAN DOUBLE-X Negative Film 5222 (black and white).
**Later:** KODAK VISION3 500T 5219 printed to VISION Color Print Film 2383.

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
closed-form model within Monte Carlo noise (χ² = 99 for 105 patches; typical
uncertainty 0.003 D). The same renders reject a model with thresholds off by 3%, one
without Poisson photon noise, and one with base + fog off by 0.005 D. This validates
the renderer and the formula against each other.

### GPU renderer

[`filmsim/render_mlx.py`](filmsim/render_mlx.py) is a single Metal kernel (via
`mx.fast.metal_kernel`) that generates the same hashed crystals as the NumPy
reference and samples the same points.
- **Match:** across 38,400 test pixels, including crops about 36 mm into the frame,
  all but 5 are identical. Those 5 each differ by a single sample point, from float32
  rounding at a grain's edge.
- **Large pixels:** each pixel is sampled on a regular sub-pixel grid at 0.2 µm pitch.
  This converges far faster than random Monte Carlo points.
- **Speed:** a 24 MP frame takes about 1.5–3 minutes on an M1, about 400× faster than
  the reference. Getting under 10 s is Step 8.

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
- KODAK VISION3 500T Color Negative Film 5219 / 7219
- KODAK VISION Color Print Film 2383 / 3383

## License

[MIT](LICENSE)
