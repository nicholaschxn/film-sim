"""Measurements on rendered film: macro density (Step 4), granularity and MTF (Step 7)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LN10 = np.log(10.0)


@dataclass(frozen=True)
class PatchDensity:
    density: float  # -log10(mean transmittance), i.e. what a large-aperture densitometer reads
    stderr: float  # standard error of `density` (block method)
    mean_transmittance: float
    stderr_transmittance: float
    blocks: int


def patch_density(transmittance: np.ndarray, blocks_per_side: int = 8) -> PatchDensity:
    """Macro density of a uniform patch, with a block-based standard error.

    The patch is cut into ``blocks_per_side**2`` equal blocks and the standard error
    of the mean transmittance is std(block means) / sqrt(n_blocks). The grain field's
    correlation length (a few µm) is far shorter than a block, so block means are
    effectively independent. The error then covers both grain noise and Monte Carlo
    sampling noise, including their spatial correlation, without modelling either.
    The density error comes from first-order propagation: se_D = se_T / (T ln 10).
    """
    T = np.asarray(transmittance, float)
    b = blocks_per_side
    h, w = (T.shape[0] // b) * b, (T.shape[1] // b) * b
    if h == 0 or w == 0:
        raise ValueError(f"patch {T.shape} too small for {b} x {b} blocks")
    means = T[:h, :w].reshape(b, h // b, b, w // b).mean(axis=(1, 3)).ravel()
    t = float(means.mean())
    se_t = float(means.std(ddof=1) / np.sqrt(means.size))
    return PatchDensity(-np.log10(t), se_t / (t * LN10), t, se_t, means.size)


# --------------------------------------------------------------------------- granularity


@dataclass(frozen=True)
class Granularity:
    sigma_d: float  # RMS of density read through the aperture (Kodak's number is 1000 x this)
    stderr: float  # approximate standard error of sigma_d
    mean_density: float
    n_independent: float  # patch area / aperture area


def disc_kernel(diameter_um: float, pixel_um: float, supersample: int = 8) -> np.ndarray:
    """Normalised circular aperture on the pixel grid (pixel coverage by supersampling)."""
    r_px = 0.5 * diameter_um / pixel_um
    n = int(np.ceil(r_px)) + 1
    s = (np.arange(supersample) + 0.5) / supersample - 0.5
    y = (np.arange(-n, n + 1)[:, None, None, None] + s[None, None, :, None])
    x = (np.arange(-n, n + 1)[None, :, None, None] + s[None, None, None, :])
    k = ((x**2 + y**2) <= r_px**2).mean(axis=(2, 3))
    return k / k.sum()


def aperture_granularity(transmittance: np.ndarray, pixel_um: float, aperture_um: float = 48.0) -> Granularity:
    """RMS density through a circular aperture scanned over a uniform patch.

    The aperture is placed at every pixel where it fits inside the patch, and the
    standard deviation of D = -log10(mean T inside the aperture) is taken. This is
    what a microdensitometer scan reports. The standard error uses the number of
    independent aperture areas: se ≈ σ / sqrt(2 n).
    """
    from scipy.signal import fftconvolve

    T = np.asarray(transmittance, float)
    k = disc_kernel(aperture_um, pixel_um)
    TA = fftconvolve(T, k, mode="valid")
    D = -np.log10(TA)
    n = TA.size * pixel_um**2 / (np.pi * (0.5 * aperture_um) ** 2)
    sd = float(D.std())
    return Granularity(sd, sd / np.sqrt(2 * max(n, 1.0)), float(-np.log10(T.mean())), float(n))


# --------------------------------------------------------------------------- MTF


def sine_modulation(transmittance: np.ndarray, pixel_um: float, freq_cpmm: float,
                    density_to_log_exposure) -> float:
    """Effective-exposure modulation of a vertical sine-wave pattern (Kodak's MTF method).

    Columns are averaged like a long scanning slit (mean transmittance, then density),
    converted to effective exposure through the characteristic curve
    (``density_to_log_exposure``: density incl. base + fog -> log10 lux-s), and fitted
    with c0 + c1 sin + c2 cos at ``freq_cpmm``. Returns sqrt(c1² + c2²) / c0. The
    pattern should span a whole number of periods.
    """
    T = np.asarray(transmittance, float)
    d = -np.log10(T.mean(axis=0))
    h_eff = 10.0 ** density_to_log_exposure(d)
    x = (np.arange(T.shape[1]) + 0.5) * pixel_um * 1e-3  # mm
    ph = 2 * np.pi * freq_cpmm * x
    A = np.stack([np.ones_like(x), np.sin(ph), np.cos(ph)], axis=1)
    c, *_ = np.linalg.lstsq(A, h_eff, rcond=None)
    return float(np.hypot(c[1], c[2]) / c[0])
