"""Deterministic, hash-based grain generation (ground rule 2).

The film plane is divided into square cells (side ``cell_um``, one grid per grain
population). Everything about the crystals in a cell is a pure function of
``(seed, population, cell x, cell y)``. That covers how many there are, where they sit,
their size, their development threshold, and the uniform variate used to draw their
photon count. No state is carried between cells, so any crop or tile of the film
regenerates exactly the same grains. The Metal port (Step 5) reproduces it by
implementing the same 32-bit integer operations.

Random variates
---------------
* ``hash32``: Chris Wellons' "triple32" integer finalizer (from his hash-prospector
  search; lower bias than the two-multiply "lowbias32"), chained over the keys.
* uniforms: the top 23 bits of a hash plus one half, divided by 2**23. These lie in
  (0, 1), never hit 0 or 1, and are exactly representable in float32.
* normals: Box-Muller on two uniforms, clipped to ``|z| <= Z_CLIP`` so crystal radii
  are bounded. The clipped mass is below 6e-7.
* per-cell crystal count: Poisson(rho * cell²) by inverse CDF.

Per crystal (population p, cell (cx, cy), index i):
  position    x = (cx + u0) * cell,  y = (cy + u1) * cell
  radius      r = r_med * exp(sigma_r * z_a)
  threshold   k = k_med(t) * exp(sigma_k * z_b). z_b belongs to the crystal; only the
              median depends on development time t.
  photon draw u_photon. The crystal absorbs N ~ Poisson(lam) photons, drawn by
              inverse CDF from u_photon, and is developable iff N >= ceil(k). That
              is the same as u_photon < P(Poisson(lam) >= ceil(k)), so N never has
              to be formed explicitly. It also means a crystal that develops at some
              exposure develops at every higher exposure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Z_CLIP = 5.0
_U23 = np.float64(1.0 / (1 << 23))

# stream identifiers (second-to-last hash key)
S_COUNT, S_POS_X, S_POS_Y, S_RADIUS_A, S_RADIUS_B, S_THRESH_A, S_THRESH_B, S_PHOTON = range(8)
S_FILTER_A, S_FILTER_B = 100, 101


def _triple32(x: np.ndarray) -> np.ndarray:
    x = x ^ (x >> np.uint32(17))
    x = x * np.uint32(0xED5AD4BB)
    x = x ^ (x >> np.uint32(11))
    x = x * np.uint32(0xAC4C1B51)
    x = x ^ (x >> np.uint32(15))
    x = x * np.uint32(0x31848BAB)
    x = x ^ (x >> np.uint32(14))
    return x


def hash32(*keys) -> np.ndarray:
    """Chained 32-bit hash of integer keys (scalars or broadcastable arrays).

    h = triple32(h ^ (key + 0x9E3779B9 + (h << 6) + (h >> 2))) for each key, starting
    from h = 0. Negative keys wrap modulo 2**32.
    """
    with np.errstate(over="ignore"):
        h = np.uint32(0)
        for k in keys:
            k = np.asarray(k).astype(np.int64).astype(np.uint32)
            h = _triple32(h ^ (k + np.uint32(0x9E3779B9) + (h << np.uint32(6)) + (h >> np.uint32(2))))
    return h


def uniform(*keys) -> np.ndarray:
    """Uniform variate in (0, 1), float64 (exactly representable in float32)."""
    return ((hash32(*keys) >> np.uint32(9)).astype(np.float64) + 0.5) * _U23


def normal_pair(*keys_without_stream, stream_a: int, stream_b: int):
    """Two independent standard normals (Box-Muller), clipped to +-Z_CLIP."""
    u1 = uniform(*keys_without_stream, stream_a)
    u2 = uniform(*keys_without_stream, stream_b)
    rad = np.sqrt(-2.0 * np.log(u1))
    z0 = np.clip(rad * np.cos(2 * np.pi * u2), -Z_CLIP, Z_CLIP)
    z1 = np.clip(rad * np.sin(2 * np.pi * u2), -Z_CLIP, Z_CLIP)
    return z0, z1


def poisson_inverse(u: np.ndarray, mean: float) -> np.ndarray:
    """Poisson(mean) variates from uniforms u by inverse CDF (vectorized)."""
    u = np.asarray(u, float)
    k = np.zeros(u.shape, dtype=np.int64)
    p = np.exp(-mean)
    if p == 0.0:
        raise ValueError(f"mean {mean} too large for direct inverse CDF; use smaller cells")
    cdf = np.full(u.shape, p)
    active = u > cdf
    n = 0
    while active.any():
        n += 1
        p = p * mean / n
        k[active] += 1
        cdf = cdf + p
        active &= u > cdf
        if n > 10 * mean + 100:  # u within rounding of 1
            break
    return k


# --------------------------------------------------------------------------- cells


@dataclass
class CellGrains:
    """Crystals of one population for a rectangular block of cells, padded per cell.

    Arrays have shape (ny, nx, M); ``valid`` marks real crystals (M = max count).
    Cell (iy, ix) of the block is global cell (cy0 + iy, cx0 + ix).
    """

    cell_um: float
    cx0: int
    cy0: int
    count: np.ndarray  # (ny, nx)
    valid: np.ndarray  # (ny, nx, M) bool
    x_um: np.ndarray
    y_um: np.ndarray
    radius_um: np.ndarray
    z_threshold: np.ndarray  # standard normal behind the threshold, k = k_med * exp(sigma_k * z)
    u_photon: np.ndarray


def generate_cells(seed: int, population: int, density_per_um2: float, radius_median_um: float,
                   radius_sigma: float, cell_um: float, cx0: int, cy0: int, nx: int, ny: int) -> CellGrains:
    """Generate the crystals of cells [cx0, cx0+nx) x [cy0, cy0+ny) for one population."""
    cy, cx = np.meshgrid(np.arange(cy0, cy0 + ny), np.arange(cx0, cx0 + nx), indexing="ij")
    count = poisson_inverse(uniform(seed, population, cx, cy, 0, S_COUNT), density_per_um2 * cell_um**2)
    M = max(int(count.max()), 1)
    i = np.arange(M)[None, None, :]
    CX, CY = cx[..., None], cy[..., None]
    keys = (seed, population, CX, CY, i)
    valid = i < count[..., None]
    x = (CX + uniform(*keys, S_POS_X)) * cell_um
    y = (CY + uniform(*keys, S_POS_Y)) * cell_um
    z_r, _ = normal_pair(*keys, stream_a=S_RADIUS_A, stream_b=S_RADIUS_B)
    z_k, _ = normal_pair(*keys, stream_a=S_THRESH_A, stream_b=S_THRESH_B)
    r = radius_median_um * np.exp(radius_sigma * z_r)
    u_ph = uniform(*keys, S_PHOTON)
    return CellGrains(cell_um, cx0, cy0, count, valid, x, y, r, z_k, u_ph)


def max_radius(radius_median_um: float, radius_sigma: float) -> float:
    """Largest crystal radius the generator can produce (|z| <= Z_CLIP)."""
    return radius_median_um * float(np.exp(radius_sigma * Z_CLIP))
