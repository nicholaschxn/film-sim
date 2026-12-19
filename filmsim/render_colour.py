"""Three-layer colour rendering (Step 12): each emulsion layer rendered as dye-cloud grain.

Each layer of a ``colour.ColourStock`` is a one-development ``model.Stock`` in coverage
mode: two sublayers whose developed crystals cover the film with dye clouds of density
D_p (overlaps add nothing). The NumPy reference (``render_ref``) or the Metal kernel
(``render_mlx``) renders it like the black-and-white film, with the same hashes. Each
pixel's value is the mean transmittance at the layer's dye peak over its lattice points.

The layers' crystals are independent, so each layer gets its own seed,
``layer_seed(seed, k)``. A pixel's dye amount is c_k = −log10(t_k) minus the fog
grains' share, which Kodak's D-min spectrum already contains (``colour.dye_amounts``).
Its spectrum and Status M densities then follow from Step 11's linear dye model.

Exactness: the mean of 10^(−c_k) over many pixels is the analytic 10^(−model density),
because both are the mean point transmittance. Applying the linear dye model per pixel
instead of per patch shifts Status M by about 0.3 σ² (σ: the pixel's dye-amount
fluctuation), well under 0.01 D here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import colour, grains as G, render_ref

LAYER_TAG = 0xC0105E  # distinguishes layer seeds from other hashes


def resolving_lattice_um(stock: colour.ColourStock, fraction: float = 0.5) -> float:
    """Lattice pitch that resolves the stock's smallest dye clouds: ``fraction`` of the
    smallest median developed radius, and never coarser than the renderers' default.

    The lattice samples each pixel at points; when the pitch is comparable to the clouds,
    the sampled pixel and aperture means carry extra noise. For the fitted 5219 the
    default 0.2 µm inflates 48 µm granularity by 12–14% in G and R (clouds 0.27–0.35 µm
    across); half the smallest cloud radius (0.068 µm) agrees with the analytic value
    within 1% (Step 12).
    """
    from .render_mlx import DEFAULT_LATTICE_UM

    r = min(layer.development(stock.time_min).developed_radius_ratio * pop.radius_median
            for layer in stock.layers for pop in layer.populations)
    return min(DEFAULT_LATTICE_UM, fraction * r)


def layer_seed(seed: int, k: int) -> int:
    """Seed of layer k (0 = B, 1 = G, 2 = R) for film seed ``seed``."""
    return int(G.hash32(seed, LAYER_TAG, k))


@dataclass
class ColourRenderResult:
    layer_transmittance: np.ndarray  # (h, w, 3) mean point transmittance at each dye peak, base + fog included
    dye_amounts: np.ndarray  # (h, w, 3) c_B, c_G, c_R above the D-min spectrum
    pixel_um: float
    origin_px: tuple[int, int]
    stats: dict = field(default_factory=dict)
    film: str = "5219"  # whose dye spectra (filmsim.stocks)

    def status_m(self, rows_per_chunk: int = 64) -> np.ndarray:
        """Status M B, G, R densities per pixel, (h, w, 3)."""
        out = np.empty(self.dye_amounts.shape)
        for r in range(0, out.shape[0], rows_per_chunk):
            out[r:r + rows_per_chunk] = colour.status_m_from_amounts(self.dye_amounts[r:r + rows_per_chunk], film=self.film)
        return out


def render(exposure, stock: colour.ColourStock, pixel_um: float, shape: tuple[int, int] | None = None,
           origin_px: tuple[int, int] = (0, 0), seed: int = 0, backend: str = "mlx",
           exposure_offset: tuple[int, int] = (0, 0), **kwargs) -> ColourRenderResult:
    """Render three layers.

    exposure: (H, W, 3) layer exposures (B, G, R) in 3200 K-equivalent lux-s at pixel
              centres, or three scalars (a uniform patch) with ``shape``.
    backend:  "mlx" (Metal, default lattice sampling), "ref" (NumPy reference; pass
              ``sampling="lattice", lattice=L`` to match the GPU) or "preview" (Step 15:
              statistical grain with each layer's exact pixel covariance; ``lattice=None``
              for box-aperture pixels, see ``preview``).
    Other arguments are passed to the backend's ``render``.
    """
    if backend == "mlx":
        from . import render_mlx as backend_mod
    elif backend == "ref":
        backend_mod = render_ref
    elif backend == "preview":
        from . import preview as backend_mod
    else:
        raise ValueError(f"unknown backend {backend!r}")
    e = np.asarray(exposure, float)
    t, stats = [], []
    for k, layer in enumerate(stock.layers):
        ek = e[k] if e.ndim == 1 else e[..., k]
        res = backend_mod.render(ek, layer, stock.time_min, pixel_um, shape=shape, origin_px=origin_px,
                                 seed=layer_seed(seed, k), exposure_offset=exposure_offset, **kwargs)
        t.append(res.transmittance)
        stats.append(res.stats)
    t = np.stack(t, axis=-1)
    amounts = -np.log10(np.maximum(t, 1e-30)) - stock.fog_grain_amounts()
    return ColourRenderResult(t, amounts, pixel_um, tuple(origin_px), {"layers": stats}, stock.film)
