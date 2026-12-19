"""ISO Status A and Status M densitometry from spectral density (ISO 5-3, Tables 3 and 4).

D_c = −log10( Σ Π_c(λ) 10^(−D(λ)) / Σ Π_c(λ) ),  c ∈ {B, G, R},

with the spectral products Π_c from ``data/densitometry/status_{a,m}.csv``: log10 values
every 10 nm, interpolated linearly in the log domain and extrapolated beyond the table
with the standard's slopes. Kodak's colour-negative curves (H-1-5219) are Status M; its
print-film curves (H-1-2383) are Status A.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import datasheet

CHANNELS = ("B", "G", "R")
STATUS_M_CSV = datasheet.DATA_DIR / "densitometry" / "status_m.csv"
STATUS_M_SLOPES_CSV = datasheet.DATA_DIR / "densitometry" / "status_m_slopes.csv"


@lru_cache(maxsize=None)
def _table(status: str = "m"):
    d = datasheet.load_csv(datasheet.DATA_DIR / "densitometry" / f"status_{status}.csv")
    s = datasheet.load_csv(datasheet.DATA_DIR / "densitometry" / f"status_{status}_slopes.csv")
    out = {}
    for c in CHANNELS:
        m = d["channel"] == c
        slope = {side: float(s["slope_log10_per_nm"][(s["channel"] == c) & (s["side"] == side)][0])
                 for side in ("short", "long")}
        out[c] = (np.asarray(d["wavelength_nm"][m], float), np.asarray(d["log10_spectral_product"][m], float),
                  slope["short"], slope["long"])
    return out


def spectral_products(wavelength_nm, status: str = "m") -> np.ndarray:
    """Relative spectral products Π_c(λ) (peak 1), shape (3, n), order B, G, R; ``status``
    "m" or "a"."""
    wl = np.asarray(wavelength_nm, float)
    rows = []
    for c in CHANNELS:
        x, v, up, down = _table(status)[c]
        lg = np.interp(wl, x, v)
        lg = np.where(wl < x[0], v[0] + up * (wl - x[0]), lg)
        lg = np.where(wl > x[-1], v[-1] + down * (wl - x[-1]), lg)
        rows.append(10.0 ** (lg - 5.0))
    return np.stack(rows)


def status_m_products(wavelength_nm) -> np.ndarray:
    """Status M spectral products (peak 1), shape (3, n), order B, G, R."""
    return spectral_products(wavelength_nm, "m")


def status_a_products(wavelength_nm) -> np.ndarray:
    """Status A spectral products (peak 1), shape (3, n), order B, G, R."""
    return spectral_products(wavelength_nm, "a")


def status_a(spectral_density, wavelength_nm) -> np.ndarray:
    """Status A B, G, R densities of spectral densities (..., n_wl) sampled on a uniform grid."""
    p = status_a_products(wavelength_nm)
    t = 10.0 ** -np.asarray(spectral_density, float)
    return -np.log10((t @ p.T) / p.sum(axis=1))


def status_m(spectral_density, wavelength_nm) -> np.ndarray:
    """Status M B, G, R densities of spectral densities (..., n_wl) sampled on a uniform grid."""
    p = status_m_products(wavelength_nm)
    t = 10.0 ** -np.asarray(spectral_density, float)
    return -np.log10((t @ p.T) / p.sum(axis=1))
