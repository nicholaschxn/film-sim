"""Step 7: set the crystal-size scale from Kodak's RMS granularity.

Mean density only fixes the crystal sizes up to a scale. Scaling every crystal radius
by s, refitting the tone curve and computing the analytic RMS granularity
(model.rms_granularity: net D 1.0, 48 µm aperture, 6½ min) gives a granularity
roughly proportional to s, while the tone fit is unchanged. This script finds the s
that reproduces the datasheet value (H-1-5222 p.2: diffuse rms granularity 14) and
prints the radii to put in ``fit.FitConfig``.

Usage: python scripts/calibrate_granularity_5222.py
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

from scipy.optimize import brentq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from filmsim import fit, model, pipeline  # noqa: E402

# the Step 2 placeholder radii that the scale multiplies
BASE_RADII = (0.50, 0.25)
BASE_K0 = (20.0, 75.0)


def config(s: float) -> fit.FitConfig:
    base = fit.FitConfig()
    pops = tuple(dataclasses.replace(p, radius_median=r * s, k_med0=k * s * s)
                 for p, r, k in zip(base.populations, BASE_RADII, BASE_K0, strict=True))
    return dataclasses.replace(base, populations=pops)


def granularity(s: float) -> float:
    res = fit.fit(config(s))
    g = 1000 * model.rms_granularity(res.stock, 6.5)
    print(f"  s = {s:.5f}: granularity {g:.3f}, worst tone error {max(res.max_abs_error.values()):.4f} D",
          flush=True)
    return g


def main():
    target = pipeline.datasheet_value("diffuse_rms_granularity")
    s = brentq(lambda s: granularity(s) - target, 0.6, 0.8, xtol=1e-4)
    print(f"scale {s:.4f}: radius_median = {BASE_RADII[0] * s:.4f}, {BASE_RADII[1] * s:.4f} µm "
          f"(target granularity {target:g})")


if __name__ == "__main__":
    main()
