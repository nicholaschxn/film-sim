"""Image spread in the emulsion: light scattering and development adjacency (Step 7).

Kodak's MTF (H-1-5222 p.2) is measured the classical way: sine-wave exposures, with
density converted back to *effective exposure* through the characteristic curve. The
response is the modulation of effective exposure over the input modulation. It rises
above 100% at low frequencies (114–124% at 2.5–10 c/mm). That rise comes from
development adjacency effects: developer exhausted under dense areas slows
development next to them. Light scattering in the emulsion then pulls the curve down
at high frequencies.

Model, applied to the exposure map before the grains are developed:

1. Scattering, in linear light: H₁ = S ⊛ H, where S is a sum of two Gaussians,
   S(f) = Σ wᵢ exp(−2π²σᵢ²f²).
2. Adjacency, in log exposure (≈ density on the straight line): an unsharp mask with
   a wide Gaussian G of width σₐ,
       log H₂ = log H₁ + a · (log H₁ − G ⊛ log H₁),
   whose response is A(f) = 1 + a(1 − exp(−2π²σₐ²f²)).

In the small-signal limit the response is S(f)·A(f), and that product is what gets
fitted to the datasheet curve (``fit_mtf``). Grain is rendered afterwards from H₂, so
spread blurs the image without touching the granularity, which Kodak measures on
uniform patches.

The filters are separable Gaussians (``scipy.ndimage.gaussian_filter``, truncated at
4σ). Each output pixel is then computed from exactly the same inputs, whatever the
size of the array, so crops and strips that carry ``margin_px`` of extra input match
the full frame bit for bit.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

TRUNCATE = 4.0
H_FLOOR = 1e-6  # lux-s; log exposure is taken above this (far below the toe at ~1e-3)


def _gauss_mtf(sigma_um, f_cpmm):
    return np.exp(-2.0 * np.pi**2 * (np.asarray(sigma_um) * 1e-3) ** 2 * np.asarray(f_cpmm, float) ** 2)


@dataclass(frozen=True)
class Spread:
    scatter_sigma_um: tuple[float, ...]
    scatter_weight: tuple[float, ...]  # sums to 1
    adjacency_gain: float
    adjacency_sigma_um: float

    # ----------------------------------------------------------------- analytic response
    def scatter_mtf(self, f_cpmm):
        f = np.asarray(f_cpmm, float)
        return sum(w * _gauss_mtf(s, f) for s, w in zip(self.scatter_sigma_um, self.scatter_weight, strict=True))

    def adjacency_mtf(self, f_cpmm):
        return 1.0 + self.adjacency_gain * (1.0 - _gauss_mtf(self.adjacency_sigma_um, f_cpmm))

    def mtf(self, f_cpmm):
        return self.scatter_mtf(f_cpmm) * self.adjacency_mtf(f_cpmm)

    # ----------------------------------------------------------------- filtering
    def margin_px(self, pixel_um: float) -> int:
        """Input pixels needed around a region for its filtered values to be exact."""
        def radius(s):  # scipy's kernel radius for a Gaussian of s pixels
            return int(TRUNCATE * s / pixel_um + 0.5)

        return max(radius(s) for s in self.scatter_sigma_um) + radius(self.adjacency_sigma_um)

    def apply(self, H: np.ndarray, pixel_um: float, mode: str = "reflect") -> np.ndarray:
        """Filtered exposure (lux-s). ``mode`` is the edge handling: "reflect" at the frame
        edges of a photo, "wrap" for periodic test patterns."""
        return self.adjacency(self.scatter(H, pixel_um, mode), pixel_um, mode)

    def scatter(self, H: np.ndarray, pixel_um: float, mode: str = "reflect") -> np.ndarray:
        """Step 1 alone: light scattering, in linear exposure."""
        from scipy.ndimage import gaussian_filter

        H = np.asarray(H, np.float64)
        return sum(w * gaussian_filter(H, s / pixel_um, mode=mode, truncate=TRUNCATE)
                   for s, w in zip(self.scatter_sigma_um, self.scatter_weight, strict=True))

    def adjacency(self, h1: np.ndarray, pixel_um: float, mode: str = "reflect") -> np.ndarray:
        """Step 2 alone: development adjacency, in log exposure."""
        from scipy.ndimage import gaussian_filter

        lh = np.log(np.maximum(h1, H_FLOOR))
        blur = gaussian_filter(lh, self.adjacency_sigma_um / pixel_um, mode=mode, truncate=TRUNCATE)
        return np.exp(lh + self.adjacency_gain * (lh - blur))

    # ----------------------------------------------------------------- io
    def to_json(self, path: Path, extra: dict | None = None):
        Path(path).write_text(json.dumps({**asdict(self), **(extra or {})}, indent=2) + "\n")

    @classmethod
    def from_json(cls, path: Path) -> "Spread":
        d = json.loads(Path(path).read_text())
        return cls(tuple(d["scatter_sigma_um"]), tuple(d["scatter_weight"]), float(d["adjacency_gain"]),
                   float(d["adjacency_sigma_um"]))


NONE = Spread((0.0,), (1.0,), 0.0, 1.0)


def fit_mtf(f_cpmm, response) -> tuple[Spread, dict]:
    """Least-squares fit of S(f)·A(f) to a measured MTF (response as a fraction), in log
    response so every frequency counts equally."""
    from scipy.optimize import least_squares

    f = np.asarray(f_cpmm, float)
    y = np.log(np.asarray(response, float))

    def make(p):
        s1, s2, w, a, sa = p
        return Spread((s1, s2), (w, 1.0 - w), a, sa)

    p0 = [2.0, 6.0, 0.5, 0.3, 80.0]
    lo, hi = [0.1, 0.1, 0.0, 0.0, 10.0], [20.0, 40.0, 1.0, 2.0, 500.0]
    res = least_squares(lambda p: np.log(make(p).mtf(f)) - y, p0, bounds=(lo, hi), x_scale=[1, 1, 0.1, 0.1, 10])
    sp = make(res.x)
    if sp.scatter_sigma_um[0] > sp.scatter_sigma_um[1]:  # order the components narrow -> wide
        sp = Spread(sp.scatter_sigma_um[::-1], sp.scatter_weight[::-1], sp.adjacency_gain, sp.adjacency_sigma_um)
    rel = sp.mtf(f) / np.exp(y) - 1.0
    return sp, {"max_rel_error": float(np.abs(rel).max()), "rms_rel_error": float(np.sqrt(np.mean(rel**2)))}
