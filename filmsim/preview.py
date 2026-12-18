"""Statistical grain preview: the full renderer's pixel statistics without placing crystals.

The exact renderers (``render_ref`` / ``render_mlx``) generate every crystal, which takes
minutes per frame. For a preview, each pixel instead gets

* the exact mean transmittance of the Boolean model at its exposure
  (``model.net_density``), and
* grain noise with the exact pixel covariance of the lattice renderer.

Pixel covariance
----------------
With lattice sampling, a pixel's grain transmittance is the mean of T over L × L points
spaced a = pixel / L apart. Two pixels (m, n) apart therefore have

    Cov = (1/L⁴) Σ_{kx, ky} (L − |kx|)(L − |ky|) C(a · √((kx + mL)² + (ky + nL)²)),

with kx, ky in −(L−1) … L−1 and C(d) the point covariance of the transmittance field
(``model.transmittance_covariance``, exact for the Boolean model). C vanishes beyond
twice the largest developed radius (about 4 µm), so only a few neighbours are
correlated.

Noise model
-----------
Pixel transmittance is drawn log-normal, T = exp(μ + s z), with z a correlated standard
normal field. Mean and covariance of T match the Boolean model exactly when

    s² = ln(1 + Var/T̄²),   μ = ln T̄ − s²/2,   ρ_z(m, n) = ln(1 + Cov(m, n)/T̄²) / s².

In density units the noise is then Gaussian, and T is never negative. Only the first
two moments are matched; the higher moments (skew of sparse grain counts) are not.

z is a short convolution of hashed white noise: the kernel κ is the zero-phase square
root of ρ_z's spectrum, cropped to the correlation range and renormalised so z has unit
variance. ρ_z depends on exposure, so μ, s and κ are tabulated over log exposure and
interpolated per pixel. The white noise is hashed from the global pixel index, so
strips and crops join exactly, like the full renderers. The film is different, though:
a preview's grain is not the same grain as the full render's.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np

from . import grains as G
from . import model
from .render_ref import RenderResult, exposure_array

PREVIEW_TAG = 0x9E1E57  # distinguishes preview-noise hashes from grain hashes
LOG_H_RANGE = (-5.0, 1.5)  # table range in log10 lux-s; exposure outside is clamped
N_NODES = 131  # 0.05 log E spacing


def covariance_range_um(stock: model.Stock, time_min: float) -> float:
    """Distance beyond which the grain transmittance field is uncorrelated."""
    g = stock.development(time_min).developed_radius_ratio
    return 2.0 * g * max(G.max_radius(p.radius_median, p.radius_sigma) for p in stock.populations)


def _axis_terms(m: int, lattice: int, a_um: float, reach_um: float):
    """Lattice offsets along one axis between pixels m apart: (distance µm, multiplicity)."""
    k = np.arange(-(lattice - 1), lattice)
    d = (k + m * lattice) * a_um
    keep = np.abs(d) < reach_um
    return d[keep], (lattice - np.abs(k[keep])).astype(float)


def pixel_covariance(log_exposure: float, stock: model.Stock, time_min: float, pixel_um: float,
                     lattice: int, n_quad: int = 48):
    """(mean grain T, covariance array (2R+1, 2R+1)) of lattice-averaged pixels.

    Entry [R + m, R + n] is Cov(T_pix(i, j), T_pix(i + m, j + n)).
    """
    reach = covariance_range_um(stock, time_min)
    a = pixel_um / lattice
    R = max(1, math.ceil(reach / pixel_um))
    d_grid = np.linspace(0.0, reach, 2001)
    c_grid = model.transmittance_covariance(d_grid, log_exposure, stock, time_min, n_quad)
    T = 10.0 ** -float(model.net_density(np.array([log_exposure]), stock, time_min, n_quad)[0])
    cov = np.zeros((2 * R + 1, 2 * R + 1))
    terms = [_axis_terms(m, lattice, a, reach) for m in range(-R, R + 1)]
    for i, (dy, wy) in enumerate(terms):
        for j, (dx, wx) in enumerate(terms):
            if dy.size == 0 or dx.size == 0:
                continue
            d = np.hypot(dy[:, None], dx[None, :])
            c = np.interp(d, d_grid, c_grid, right=0.0)
            cov[i, j] = np.sum(wy[:, None] * wx[None, :] * c) / lattice**4
    return T, cov


def correlation_kernel(rho: np.ndarray) -> np.ndarray:
    """Zero-phase kernel κ, same shape as ``rho``, with κ ⊛ κ ≈ rho and Σκ² = 1."""
    R = rho.shape[0] // 2
    n = 8 * (2 * R + 1)
    pad = np.zeros((n, n))
    idx = np.arange(-R, R + 1) % n
    pad[np.ix_(idx, idx)] = rho
    spec = np.maximum(np.fft.fft2(pad).real, 0.0)
    k = np.fft.ifft2(np.sqrt(spec)).real
    kern = k[np.ix_(idx, idx)]
    return kern / np.sqrt(np.sum(kern**2))


@dataclass
class PreviewTables:
    log_h: np.ndarray  # nodes, log10 lux-s
    mu: np.ndarray  # mean of ln T_grain
    s: np.ndarray  # sd of ln T_grain
    kernels: np.ndarray  # (nodes, 2R+1, 2R+1)
    base_fog: float
    pixel_um: float
    lattice: int

    @property
    def radius(self) -> int:
        return self.kernels.shape[1] // 2


def build_tables(stock: model.Stock, time_min: float, pixel_um: float, lattice: int,
                 log_h_range=LOG_H_RANGE, n_nodes: int = N_NODES) -> PreviewTables:
    log_h = np.linspace(*log_h_range, n_nodes)
    mu, s, kernels = [], [], []
    for le in log_h:
        T, cov = pixel_covariance(float(le), stock, time_min, pixel_um, lattice)
        R = cov.shape[0] // 2
        rel = np.maximum(cov / (T * T), -0.999)
        s2 = np.log1p(rel[R, R])
        mu.append(math.log(T) - 0.5 * s2)
        s.append(math.sqrt(s2))
        if s2 > 1e-12:
            kernels.append(correlation_kernel(np.log1p(rel) / s2))
        else:  # no grain (or no exposure): any unit kernel will do
            k = np.zeros_like(cov)
            k[R, R] = 1.0
            kernels.append(k)
    return PreviewTables(log_h, np.array(mu), np.array(s), np.array(kernels),
                         stock.development(time_min).base_fog_density, pixel_um, lattice)


def white_noise(seed: int, gy: np.ndarray, gx: np.ndarray) -> np.ndarray:
    """Hashed standard normals per global pixel (Box-Muller, clipped at ±Z_CLIP)."""
    z, _ = G.normal_pair(seed, PREVIEW_TAG, gx, gy, stream_a=G.S_FILTER_A, stream_b=G.S_FILTER_B)
    return z.astype(np.float32)


def _interp_index(tables: PreviewTables, H: np.ndarray):
    le = np.log10(np.maximum(H, 1e-30))
    lo, hi = tables.log_h[0], tables.log_h[-1]
    f = (np.clip(le, lo, hi) - lo) / (tables.log_h[1] - lo)
    i0 = np.minimum(f.astype(np.int64), len(tables.log_h) - 2)
    return i0, (f - i0).astype(np.float32)


def render_tables(tables: PreviewTables, exposure, shape=None, origin_px=(0, 0), seed: int = 0,
                  exposure_offset=(0, 0)) -> RenderResult:
    """Preview of a crop; same exposure conventions as ``render_ref.render``."""
    H, (h, w), (ey, ex) = exposure_array(exposure, shape, exposure_offset)
    Hc = np.broadcast_to(H, (1, 1)) if H.shape == (1, 1) else H[ey:ey + h, ex:ex + w]
    Hc = np.broadcast_to(Hc, (h, w))
    i0, t = _interp_index(tables, Hc)
    R = tables.radius
    gy, gx = np.meshgrid(origin_px[0] - R + np.arange(h + 2 * R), origin_px[1] - R + np.arange(w + 2 * R),
                         indexing="ij")
    wn = white_noise(seed, gy, gx)
    z = np.zeros((h, w), np.float32)
    k0 = tables.kernels.astype(np.float32)
    for m in range(2 * R + 1):
        for n in range(2 * R + 1):
            coef = k0[i0, m, n] * (1 - t) + k0[i0 + 1, m, n] * t
            z += coef * wn[m:m + h, n:n + w]
    mu = (tables.mu[i0] * (1 - t) + tables.mu[i0 + 1] * t).astype(np.float32)
    s = (tables.s[i0] * (1 - t) + tables.s[i0 + 1] * t).astype(np.float32)
    t_grain = np.exp(mu + s * z)
    n_samples = tables.lattice**2
    t_total = t_grain * np.float32(10.0 ** -tables.base_fog)
    t_floor = np.float32(0.5 / n_samples * 10.0 ** -tables.base_fog)  # as the full renderers
    density = -np.log10(np.maximum(t_total, t_floor))
    return RenderResult(t_total, density, t_grain, tables.pixel_um, tuple(origin_px),
                        {"renderer": "preview", "lattice": tables.lattice})


class PreviewRenderer:
    """Drop-in for ``render_mlx.render`` in ``pipeline.develop``; tables are cached per
    (time, pixel size, lattice)."""

    thread_safe = True  # the pipeline may call it from several threads at once

    def __init__(self):
        self._cache: dict = {}
        self._lock = threading.Lock()

    def tables(self, stock, time_min, pixel_um, lattice) -> PreviewTables:
        key = (id(stock), time_min, pixel_um, lattice)
        with self._lock:
            if key not in self._cache:
                self._cache[key] = build_tables(stock, time_min, pixel_um, lattice)
            return self._cache[key]

    def __call__(self, exposure, stock, time_min, pixel_um, shape=None, exposure_offset=(0, 0),
                 origin_px=(0, 0), seed=0, lattice=16):
        tab = self.tables(stock, time_min, pixel_um, lattice)
        return render_tables(tab, exposure, shape, origin_px, seed, exposure_offset)


def render(exposure, stock, time_min, pixel_um, shape=None, origin_px=(0, 0), seed=0, lattice=16,
           exposure_offset=(0, 0)) -> RenderResult:
    """One-off preview render (builds the tables each call)."""
    return render_tables(build_tables(stock, time_min, pixel_um, lattice), exposure, shape, origin_px,
                         seed, exposure_offset)
