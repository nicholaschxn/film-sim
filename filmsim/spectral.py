"""Black-and-white spectral weighting: film exposure from colorimetric (XYZ) data.

A camera does not record spectra, so the film's spectral sensitivity S(λ) is
approximated by a linear combination of the CIE 1931 colour-matching functions:

    S(λ) ≈ a·x̄(λ) + b·ȳ(λ) + c·z̄(λ),   film exposure ∝ a·X + b·Y + c·Z.

The fit is weighted by a 5500 K blackbody, so it is most accurate for daylight-like
spectra.

The weights are normalised so that, for the 5500 K sensitometer illuminant, the
weighted exposure equals photopic illuminance: a·X + b·Y + c·Z = Y. The tone model's
lux-seconds are daylight lux-seconds, so with this normalisation they stay valid. Under
other light the film responds by S(λ), not by V(λ). Tungsten, for example, comes out
about 1/3 stop slower, which agrees with the datasheet's tungsten EI of 200 against 250
in daylight (see ``film_to_photopic_ratio``).

Colour-matching functions: the multi-lobe Gaussian fit of Wyman, Sloan & Shirley,
"Simple Analytic Approximations to the CIE XYZ Color Matching Functions", JCGT 2(2),
2013. Its ȳ is within 0.007 of the tabulated CIE V(λ) in ``filmsim.units``.

Film sensitivity: H-1-5222 p.3, "Spectral Sensitivity Curves", digitized in
``data/double_x_5222/spectral_sensitivity.csv``. That CSV gives log10 of the
reciprocal energy (erg/cm²) needed to reach a density above gross fog. The X, Y and
Z integrals are energy-weighted too, so the two are consistent.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import datasheet, units

SENSITIVITY_CSV = datasheet.DATA_DIR / "double_x_5222" / "spectral_sensitivity.csv"
# Density above gross fog of the sensitivity curve used. The 1.0 curve (420-660 nm) is
# preferred to the 0.3 one (400-670 nm): it predicts a 3200 K / 5500 K speed ratio of 0.81,
# matching the datasheet's EI 200 / 250 = 0.80, where the 0.3 curve gives 0.68 (EI ~160).
DEFAULT_LEVEL = 1.0
FIT_TEMPERATURE_K = 5500.0


def _g(x, mu, s1, s2):
    s = np.where(x < mu, s1, s2)
    return np.exp(-0.5 * ((x - mu) / s) ** 2)


def cmf_xyz(wavelength_nm) -> np.ndarray:
    """CIE 1931 2° colour-matching functions (Wyman et al. 2013), shape (3, n)."""
    x = np.asarray(wavelength_nm, float)
    xb = 1.056 * _g(x, 599.8, 37.9, 31.0) + 0.362 * _g(x, 442.0, 16.0, 26.7) - 0.065 * _g(x, 501.1, 20.4, 26.2)
    yb = 0.821 * _g(x, 568.8, 46.9, 40.5) + 0.286 * _g(x, 530.9, 16.3, 31.1)
    zb = 1.217 * _g(x, 437.0, 11.8, 36.0) + 0.681 * _g(x, 459.0, 26.0, 13.8)
    return np.stack([xb, yb, zb])


def film_sensitivity(wavelength_nm, level: float = DEFAULT_LEVEL) -> np.ndarray:
    """Relative spectral sensitivity (linear, peak 1), 0 outside the digitized range."""
    d = datasheet.load_csv(SENSITIVITY_CSV)
    m = np.isclose(np.asarray(d["density_above_gross_fog"], float), level)
    if not m.any():
        raise ValueError(f"no spectral sensitivity curve at density {level}")
    wl = np.asarray(d["wavelength_nm"], float)[m]
    s = 10.0 ** np.asarray(d["log_sensitivity"], float)[m]
    s /= s.max()
    return np.interp(wavelength_nm, wl, s, left=0.0, right=0.0)


@lru_cache(maxsize=None)
def xyz_weights(level: float = DEFAULT_LEVEL) -> np.ndarray:
    """(a, b, c) with film exposure = a·X + b·Y + c·Z, normalised to equal Y at 5500 K."""
    wl = np.arange(380.0, 780.0 + 0.5, 1.0)
    cmf = cmf_xyz(wl)
    s = film_sensitivity(wl, level)
    w = np.sqrt(units.blackbody(wl, FIT_TEMPERATURE_K))
    coef, *_ = np.linalg.lstsq((cmf * w).T, s * w, rcond=None)
    xyz_day = blackbody_xyz(FIT_TEMPERATURE_K)
    return coef / (coef @ xyz_day) * xyz_day[1]


def blackbody_xyz(temperature_k: float) -> np.ndarray:
    """XYZ of a blackbody (arbitrary scale)."""
    wl = np.arange(380.0, 780.0 + 0.5, 1.0)
    return np.trapezoid(cmf_xyz(wl) * units.blackbody(wl, temperature_k), wl, axis=1)


def film_to_photopic_ratio(temperature_k: float, level: float = DEFAULT_LEVEL, exact: bool = False) -> float:
    """Film-weighted exposure per photopic lux for a blackbody, relative to 5500 K.

    exact=False uses the XYZ approximation; exact=True integrates S(λ) directly.
    """
    if not exact:
        xyz = blackbody_xyz(temperature_k)
        return float(xyz_weights(level) @ xyz / xyz[1])
    wl = np.arange(380.0, 780.0 + 0.5, 1.0)
    s = film_sensitivity(wl, level)
    v = cmf_xyz(wl)[1]

    def ratio(t):
        e = units.blackbody(wl, t)
        return np.trapezoid(s * e, wl) / np.trapezoid(v * e, wl)

    return float(ratio(temperature_k) / ratio(FIT_TEMPERATURE_K))
