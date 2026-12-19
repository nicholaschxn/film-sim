"""NumPy reference renderer (Step 3): Monte Carlo grain rendering, Newson-style.

Written for clarity and as the ground truth for the MLX renderer, not for speed. Keep
crops small (about 256 x 256 pixels).

Pipeline for one crop
---------------------
1. **Grains.** For each grain population, crystals are generated per cell by
   ``grains.generate_cells``, which is deterministic and hash-based. Each population
   has its own cell grid with side ``CELL_FACTOR * max crystal radius``. Developed
   discs have radius ``g * r`` with ``g <= CELL_FACTOR``, so a disc can only cover
   points in its own cell or the 8 cells around it. The cell grid depends only on the
   crystal-size distribution, never on exposure or development, so the same film
   carries the same crystals whatever the processing.
2. **Exposure.** Each crystal absorbs ``N ~ Poisson(lam)`` photons, where
   ``lam = q * K * pi r^2 * H(x, y)`` and H is bilinearly interpolated from the
   exposure map at the crystal centre. It develops iff ``N >= ceil(k)``, with threshold
   ``k = k_med(t) * exp(sigma_k * z)``. The model is identical to ``filmsim.model``.
3. **Rendering.** Two ways to sample each output pixel:

   *Gaussian* (default; Newson et al., "Realistic Film Grain Rendering", IPOL 2017). Each
   output pixel is the average transmittance at ``n_samples`` points scattered around
   the pixel centre with Gaussian offsets (std ``filter_sigma_px`` pixels). That is a
   Monte Carlo estimate of the transmittance convolved with a Gaussian sampling
   aperture. At a point, light passes each covering developed disc with probability
   ``1 - opacity``, so for opaque grains T = 0 when any disc covers the point. The
   offsets are hashed from the global pixel index and sample number, so they are
   deterministic and independent between pixels.

   *Lattice.* T is averaged over a regular L x L grid of points inside the pixel
   (a box aperture the size of the pixel). For pixels much larger than grains this
   converges far faster than random points, because it is measuring the area of
   disc-shaped regions. This is the estimator the MLX renderer uses at large pixels.
4. **Output.** Transmittance including base + fog, ``T = T_grains * 10**(-D_min)``,
   and density ``D = -log10 T``. With opaque grains a pixel can have every sample
   point covered (T = 0). The Monte Carlo estimate then only says T < 1/n_samples, so
   the density map floors T at half a sample, ``0.5 / n_samples``. The transmittance
   map is left unfloored.

Coordinates: pixel (iy, ix) of a crop whose top-left pixel is ``origin_px`` has its
centre at ``((origin_px[1] + ix + 0.5) * pixel_um, (origin_px[0] + iy + 0.5) * pixel_um)``
in film µm. Adjacent crops therefore join seamlessly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import gammainc

from . import grains as G
from .model import Stock

CELL_FACTOR = 2.0  # cell side / max crystal radius; developed radius ratio must be <= this
FILTER_TAG = 0xF117E7  # distinguishes filter-offset hashes from grain hashes


@dataclass
class RenderResult:
    transmittance: np.ndarray  # incl. base + fog
    density: np.ndarray
    grain_transmittance: np.ndarray  # silver only (before base + fog)
    pixel_um: float
    origin_px: tuple[int, int]
    stats: dict = field(default_factory=dict)


def _bilinear(img: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
    """Sample img at fractional pixel-centre coordinates, clamping at the edges."""
    h, w = img.shape
    fy = np.clip(fy, 0.0, h - 1.0)
    fx = np.clip(fx, 0.0, w - 1.0)
    y0 = np.minimum(np.floor(fy).astype(np.int64), h - 2) if h > 1 else np.zeros(fy.shape, np.int64)
    x0 = np.minimum(np.floor(fx).astype(np.int64), w - 2) if w > 1 else np.zeros(fx.shape, np.int64)
    ty = fy - y0 if h > 1 else np.zeros(fy.shape)
    tx = fx - x0 if w > 1 else np.zeros(fx.shape)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    return ((1 - ty) * ((1 - tx) * img[y0, x0] + tx * img[y0, x1])
            + ty * ((1 - tx) * img[y1, x0] + tx * img[y1, x1]))


def sample_offsets(seed: int, gy: np.ndarray, gx: np.ndarray, n_samples: int, sigma_px: float):
    """Gaussian Monte Carlo offsets (pixels), shape (h, w, n_samples) each."""
    s = np.arange(n_samples)[None, None, :]
    dy, dx = G.normal_pair(seed, FILTER_TAG, gx[..., None], gy[..., None], s,
                           stream_a=G.S_FILTER_A, stream_b=G.S_FILTER_B)
    return sigma_px * dy, sigma_px * dx


def lattice_offsets(lattice: int):
    """Regular sub-pixel sample offsets (pixels, from the pixel's top-left corner)."""
    c = (np.arange(lattice) + 0.5) / lattice
    oy, ox = np.meshgrid(c, c, indexing="ij")
    return oy.ravel(), ox.ravel()


def fog_rescaled(u, fog: float):
    """The photon uniform after the fog draw: a crystal is fog (always developed) when
    u < fog; otherwise u is rescaled to (u - fog) / (1 - fog), a fresh uniform for the
    photon test. Fog crystals get -1, which passes any test. fog = 0 leaves u unchanged."""
    if fog <= 0.0:
        return u
    return np.where(u < fog, -1.0, (u - fog) / (1.0 - fog))


def exposure_array(exposure, shape, offset=(0, 0)):
    """(H, output shape, offset) from a scalar or an array with an optional margin."""
    H = np.asarray(exposure, float)
    ey, ex = (int(v) for v in offset)
    if H.ndim == 0:
        if shape is None:
            raise ValueError("shape is required for a scalar exposure")
        return np.full((1, 1), float(H)), tuple(shape), (0, 0)
    if shape is None:
        shape = (H.shape[0] - 2 * ey, H.shape[1] - 2 * ex)
    h, w = shape
    if h <= 0 or w <= 0 or ey < 0 or ex < 0 or ey + h > H.shape[0] or ex + w > H.shape[1]:
        raise ValueError(f"crop {shape} at offset {offset} does not fit in exposure array {H.shape}")
    return H, (h, w), (ey, ex)


def exposure_margin_px(stock: Stock, time_min: float, pixel_um: float, sampling: str = "lattice",
                       filter_sigma_px: float = 0.5) -> int:
    """Pixels of exposure needed around a crop so that every crystal that can touch it
    is exposed by interpolation, not by edge clamping (see ``render``)."""
    g = stock.development(time_min).developed_radius_ratio
    reach = max(g * G.max_radius(p.radius_median, p.radius_sigma) for p in stock.populations) / pixel_um
    if sampling == "gaussian":
        reach += G.Z_CLIP * filter_sigma_px
    return int(np.ceil(reach)) + 2


def render(exposure, stock: Stock, time_min: float, pixel_um: float, shape: tuple[int, int] | None = None,
           origin_px: tuple[int, int] = (0, 0), seed: int = 0, n_samples: int = 32,
           filter_sigma_px: float = 0.5, sampling: str = "gaussian", lattice: int = 16,
           chunk: int = 131072, exposure_offset: tuple[int, int] = (0, 0)) -> RenderResult:
    """Render a crop.

    exposure: 2-D array of exposure in lux-seconds at pixel centres, or a scalar
              (uniform patch) together with ``shape``.
    exposure_offset: (row, col) index in ``exposure`` of the crop's first pixel. Each
              crystal is exposed at its centre by bilinear interpolation, clamped at the
              edge of ``exposure``. Crystals just outside the crop therefore need the
              exposure there: give a margin of ``exposure_margin_px`` around the crop,
              and crops of a non-uniform exposure join exactly. ``shape`` defaults to
              the array minus the margin on both sides.
    sampling: "gaussian" (Newson Monte Carlo: ``n_samples`` hashed Gaussian offsets,
              std ``filter_sigma_px``) or "lattice" (a regular ``lattice`` x ``lattice``
              grid of points inside each pixel, i.e. a box-filter aperture the size
              of the pixel; ``n_samples`` and ``filter_sigma_px`` are ignored).
    """
    H, (h, w), (ey, ex) = exposure_array(exposure, shape, exposure_offset)
    dev = stock.development(time_min)
    if dev.developed_radius_ratio > CELL_FACTOR:
        raise ValueError(f"developed radius ratio {dev.developed_radius_ratio} exceeds CELL_FACTOR {CELL_FACTOR}")
    K = stock.photons_per_um2_per_lux_s

    # --- sample points in film µm, shape (h, w, S)
    gy, gx = np.meshgrid(origin_px[0] + np.arange(h), origin_px[1] + np.arange(w), indexing="ij")
    if sampling == "gaussian":
        oy, ox = sample_offsets(seed, gy, gx, n_samples, filter_sigma_px)
        py = ((gy[..., None] + 0.5 + oy) * pixel_um).ravel()
        px = ((gx[..., None] + 0.5 + ox) * pixel_um).ravel()
    elif sampling == "lattice":
        ly, lx = lattice_offsets(lattice)
        n_samples = lattice * lattice
        py = ((gy[..., None] + ly) * pixel_um).ravel()
        px = ((gx[..., None] + lx) * pixel_um).ravel()
    else:
        raise ValueError(f"unknown sampling {sampling!r}")
    count = np.zeros(py.shape, dtype=np.int32)  # overlapping discs (default mode)
    t_cover = np.ones(py.shape)  # coverage mode: product of covered sublayers' transmittances

    def exposure_at(x_um, y_um):
        return _bilinear(H, y_um / pixel_um - origin_px[0] - 0.5 + ey, x_um / pixel_um - origin_px[1] - 0.5 + ex)

    stats = {"crystals": [], "developed": []}
    for p, (pop, k_med) in enumerate(zip(stock.populations, dev.threshold_median, strict=True)):
        cell = CELL_FACTOR * G.max_radius(pop.radius_median, pop.radius_sigma)
        cx0, cy0 = int(np.floor(px.min() / cell)) - 1, int(np.floor(py.min() / cell)) - 1
        nx = int(np.floor(px.max() / cell)) + 2 - cx0
        ny = int(np.floor(py.max() / cell)) + 2 - cy0
        cg = G.generate_cells(seed, p, pop.density, pop.radius_median, pop.radius_sigma, cell, cx0, cy0, nx, ny)

        # --- exposure -> developable?
        lam = pop.quantum_efficiency * K * np.pi * cg.radius_um**2 * exposure_at(cg.x_um, cg.y_um)
        k = k_med * np.exp(pop.threshold_sigma * cg.z_threshold)
        developed = cg.valid & (fog_rescaled(cg.u_photon, dev.fog(p)) < gammainc(np.ceil(k), lam))
        stats["crystals"].append(int(cg.valid.sum()))
        stats["developed"].append(int(developed.sum()))

        # --- pack developed discs per cell: (ncells, Md)
        order = np.argsort(~developed, axis=-1, kind="stable")
        Md = max(int(developed.sum(-1).max()), 1)
        take = order[..., :Md]
        dv = np.take_along_axis(developed, take, -1).reshape(ny * nx, Md)
        dx_ = np.take_along_axis(cg.x_um, take, -1).reshape(ny * nx, Md)
        dy_ = np.take_along_axis(cg.y_um, take, -1).reshape(ny * nx, Md)
        r2 = (dev.developed_radius_ratio * np.take_along_axis(cg.radius_um, take, -1)).reshape(ny * nx, Md) ** 2
        r2 = np.where(dv, r2, -1.0)  # empty slots never cover

        # --- coverage: count developed discs covering each sample point
        pcx = np.floor(px / cell).astype(np.int64) - cx0
        pcy = np.floor(py / cell).astype(np.int64) - cy0
        count_p = np.zeros(py.shape, dtype=np.int32)
        for a in range(0, py.size, chunk):
            b = slice(a, a + chunk)
            qx, qy = px[b, None], py[b, None]
            n = np.zeros(qx.shape[0], dtype=np.int32)
            for oy_ in (-1, 0, 1):
                for ox_ in (-1, 0, 1):
                    idx = (pcy[b] + oy_) * nx + (pcx[b] + ox_)
                    d2 = (dx_[idx] - qx) ** 2 + (dy_[idx] - qy) ** 2
                    n += np.sum(d2 <= r2[idx], axis=1, dtype=np.int32)
            count_p[b] = n
        if dev.coverage_density:
            t_cover *= np.where(count_p > 0, dev.cover_transmittance(p), 1.0)
        else:
            count += count_p

    if dev.coverage_density:
        t_point = t_cover
    else:
        t_point = (1.0 - dev.opacity) ** count if dev.opacity < 1.0 else (count == 0).astype(float)
    t_grain = t_point.reshape(h, w, n_samples).mean(axis=-1)
    t_total = t_grain * 10.0 ** (-dev.base_fog_density)
    t_floor = 0.5 / n_samples * 10.0 ** (-dev.base_fog_density)
    density = -np.log10(np.maximum(t_total, t_floor))
    return RenderResult(t_total, density, t_grain, pixel_um, tuple(origin_px), stats)
