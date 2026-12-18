"""Analytic exposure -> density model for a black-and-white negative emulsion.

Grain model (lengths in µm, areas in µm², exposure H in lux-seconds)
--------------------------------------------------------------------
For each grain population p (an emulsion may blend several):

* Crystal centres form a Poisson process with areal intensity ``rho_p`` [1/µm²]. The
  emulsion's depth is projected onto the film plane, so rho counts every crystal above
  one µm² of film.
* Crystal size: equivalent-circle projected radius ``r`` is log-normal, with median
  ``r_med_p`` and ln-space standard deviation ``sigma_r_p``.
* Absorbed photons: ``N ~ Poisson(lam)``, where ``lam = q_p * K * pi r^2 * H`` and K is
  photons per µm² per lux-second for the exposing illuminant (see units.py).
* Development threshold: each grain draws ``k`` from a log-normal distribution (median
  ``k_med_p(t)``, ln-sd ``sigma_k_p``). The grain is developable when ``N >= k``.
  Because N is an integer this is the same as ``N >= ceil(k)``. The median threshold
  depends on the development time ``t``: longer development reduces smaller latent
  images.
* A developed grain is a disc of radius ``g(t) * r`` and opacity ``alpha``, centred on
  the crystal. The silver grows larger than the crystal, so g >= 1.
* Base + fog density ``D_min(t)`` is added separately.

Developability is an independent mark on each Poisson point. The developed grains are
therefore again a Poisson process of discs (a Boolean model), and the probability
that a point on the film is *not* shadowed is

    T = exp( - sum_p rho_p * E_r[ P_dev,p(lam(r, H)) * alpha * pi (g r)^2 ] )

(for partially transparent discs, E[(1-alpha)^M] = exp(-alpha * mean M) for Poisson M).
The large-aperture (macro) density is

    D(H) = D_min + (-log10 T) = D_min + (1/ln 10) * sum_p rho_p * E_r[...]

This is the exact expectation of the Monte Carlo renderer (Steps 3-4). The renderer
draws grains from the same distributions and measures the mean transmittance.

P_dev(lam) = P(N >= k) = sum_{n>=1} Pois(n; lam) * Phi((ln n - ln k_med) / sigma_k)
is computed exactly for lam < LAM_EXACT and with a normal approximation above it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
from scipy.special import gammaln, ndtr

from .units import PHOTONS_PER_UM2_PER_LUX_S_DAYLIGHT

LN10 = np.log(10.0)
LAM_EXACT = 1000.0  # exact Poisson sum below this mean photon count
_TABLE_STEP = 0.01  # ln(lam) spacing of the P_dev lookup table
_TABLE_LO = np.log(1e-4)


# --------------------------------------------------------------------------- parameters


@dataclass(frozen=True)
class GrainPopulation:
    """One silver-halide crystal population (emulsion component)."""

    density: float  # crystals per µm² of film, projected through the emulsion depth
    radius_median: float  # µm, equivalent-circle projected crystal radius
    radius_sigma: float  # ln-space standard deviation of the radius
    quantum_efficiency: float  # absorbed, latent-image-forming photons per incident photon
    threshold_sigma: float  # ln-space standard deviation of the per-grain photon threshold


@dataclass(frozen=True)
class Development:
    """Processing-dependent parameters for one development condition."""

    time_min: float
    threshold_median: tuple[float, ...]  # photons, one per grain population
    developed_radius_ratio: float  # developed silver radius / crystal radius (>= 1)
    base_fog_density: float
    opacity: float = 1.0  # fraction of light a developed grain blocks


@dataclass(frozen=True)
class Stock:
    populations: tuple[GrainPopulation, ...]
    developments: tuple[Development, ...]
    photons_per_um2_per_lux_s: float = PHOTONS_PER_UM2_PER_LUX_S_DAYLIGHT
    notes: dict = field(default_factory=dict, compare=False, hash=False)

    def development(self, time_min: float) -> Development:
        for d in self.developments:
            if abs(d.time_min - time_min) < 1e-9:
                return d
        raise KeyError(f"no development at {time_min} min; have {[d.time_min for d in self.developments]}")

    def with_illuminant(self, photons_per_um2_per_lux_s: float) -> "Stock":
        return replace(self, photons_per_um2_per_lux_s=photons_per_um2_per_lux_s)


# --------------------------------------------------------------------------- P(developable)


def _p_dev_exact(lam: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """sum_{n>=1} Pois(n; lam) * Phi((ln n - mu)/sigma), truncated at lam ± (8 sqrt(lam) + 8)."""
    lam = np.asarray(lam, float)
    half = np.ceil(8.0 * np.sqrt(lam) + 8.0)
    n0 = np.maximum(np.floor(lam - half), 0.0)
    width = int(2 * half.max() + 1)
    n = n0[:, None] + np.arange(width)[None, :]
    with np.errstate(divide="ignore"):
        logpmf = n * np.log(lam)[:, None] - lam[:, None] - gammaln(n + 1.0)
        cdf_k = np.where(n >= 1, ndtr((np.log(np.maximum(n, 1.0)) - mu) / sigma), 0.0)
    return np.sum(np.exp(logpmf) * cdf_k, axis=1)


def _p_dev_large(lam: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """Normal approximation for large lam: ln N ~ Normal(ln lam - 1/(2 lam), 1/lam)."""
    return ndtr((np.log(lam) - 0.5 / lam - mu) / np.sqrt(sigma**2 + 1.0 / lam))


@lru_cache(maxsize=256)
def _p_dev_table(mu: float, sigma: float):
    x = np.arange(_TABLE_LO, np.log(LAM_EXACT) + _TABLE_STEP, _TABLE_STEP)
    return x, _p_dev_exact(np.exp(x), mu, sigma)


def p_developable(lam, threshold_median: float, threshold_sigma: float) -> np.ndarray:
    """P(Poisson(lam) >= k) with k ~ LogNormal(ln threshold_median, threshold_sigma)."""
    lam = np.asarray(lam, float)
    mu, sigma = float(np.log(threshold_median)), float(max(threshold_sigma, 1e-6))
    flat = lam.ravel()
    out = np.zeros_like(flat)
    big = flat >= LAM_EXACT
    if big.any():
        out[big] = _p_dev_large(flat[big], mu, sigma)
    small = (~big) & (flat > 0)
    if small.any():
        x, p = _p_dev_table(mu, sigma)
        ll = np.log(flat[small])
        vals = np.interp(ll, x, p)
        # below the table: P ~ lam * P(k <= 1) (only n = 1 contributes)
        tiny = ll < x[0]
        vals[tiny] = flat[small][tiny] * ndtr(-mu / sigma)
        out[small] = vals
    return out.reshape(lam.shape)


# --------------------------------------------------------------------------- density


def _lognormal_nodes(median: float, sigma: float, n: int):
    """Gauss-Hermite nodes/weights for E[f(r)] with ln r ~ Normal(ln median, sigma)."""
    x, w = _hermgauss(n)
    return median * np.exp(np.sqrt(2.0) * sigma * x), w / np.sqrt(np.pi)


@lru_cache(maxsize=8)
def _hermgauss(n: int):
    return np.polynomial.hermite.hermgauss(n)


def net_density(log_exposure, stock: Stock, time_min: float, n_quad: int = 48,
                per_population: bool = False):
    """Expected density above base + fog at log10(H / lux-s) for one development time."""
    H = 10.0 ** np.asarray(log_exposure, float)
    dev = stock.development(time_min)
    K = stock.photons_per_um2_per_lux_s
    parts = []
    for pop, k_med in zip(stock.populations, dev.threshold_median, strict=True):
        r, w = _lognormal_nodes(pop.radius_median, pop.radius_sigma, n_quad)
        lam = pop.quantum_efficiency * K * np.pi * r[None, :] ** 2 * H[..., None]
        pdev = p_developable(lam, k_med, pop.threshold_sigma)
        dev_area = dev.opacity * np.pi * (dev.developed_radius_ratio * r) ** 2
        parts.append(pop.density * np.sum(pdev * dev_area * w, axis=-1) / LN10)
    return parts if per_population else np.sum(parts, axis=0)


def density(log_exposure, stock: Stock, time_min: float, n_quad: int = 48):
    """Expected (macro) density including base + fog."""
    return stock.development(time_min).base_fog_density + net_density(log_exposure, stock, time_min, n_quad)


def max_density(stock: Stock, time_min: float) -> float:
    """Density when every crystal has developed (the Boolean-model ceiling)."""
    dev = stock.development(time_min)
    total = 0.0
    for pop in stock.populations:
        mean_r2 = pop.radius_median**2 * np.exp(2 * pop.radius_sigma**2)
        total += pop.density * dev.opacity * np.pi * dev.developed_radius_ratio**2 * mean_r2
    return dev.base_fog_density + total / LN10
