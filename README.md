# film-sim

A physics-based film simulation that develops RAW photos the way real film would,
calibrated against published Kodak datasheets. Built for Apple Silicon with
[MLX](https://github.com/ml-explore/mlx) Metal kernels.

> **Status:** early prototype. Step 1 of 8: Double-X 5222 datasheet curves are
> digitized in [`data/double_x_5222/`](data/double_x_5222/) and awaiting checkpoint
> review. See [PLAN.md](PLAN.md) for the full roadmap.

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
