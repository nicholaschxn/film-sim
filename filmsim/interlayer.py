"""Interlayer (DIR) effects (Step 13): development in one layer inhibiting another.

Colour negatives carry development-inhibitor-releasing (DIR) couplers. Where a layer
develops, it releases inhibitor that diffuses into the other layers and slows their
development. Kodak's characteristic curves are measured with neutral (white-light)
exposures, so whatever inhibition a neutral produces is already inside them. What
changes for a coloured subject is the *difference*: a red object develops the red layer
more than a neutral of the same green exposure would, and that extra development holds
back the green layer, so the colour comes out more saturated.

Model (first order, one pass, on the mean dye amounts):

    log10 H_k → log10 H_k − Σ_j M_kj · G_σ ⊛ [c_j(H_j) − c_j(H_k)],

with c_j the layer's mean dye amount (``model.density`` of the stock), M_kj the
inhibition of layer k per unit of layer j's extra dye (log E per unit dye amount), and
G_σ the inhibitor's lateral diffusion. For a neutral subject H_j = H_k at every point,
so the bracket vanishes and the datasheet curves are reproduced exactly, edges included
(each layer's own adjacency is in its MTF fit). Grain is then rendered at the effective
exposure.

**Unfitted.** Kodak publishes no interlayer data and the default is off. One datasheet
cross-check bears on it (Step 10). Kodak's spectral sensitivities are measured with
narrow-band light, which exposes one layer alone; its characteristic curves with white
light. Narrow-band light leaves the other layers at fog, which removes their inhibition
of the exposed layer, and also their dyes' share of its Status M density. Read at D-min
+ 0.2, the narrow-band graph is faster than the curves by B +0.20 (about 0.04 of it a
UV cut), G −0.04, R −0.07 log E. Cross-absorption alone predicts B −0.03, G −0.14,
R −0.04, so the data point to inhibition of blue (strong) and green (moderate), and
little of red. ``kodak_gap_preset`` sizes each row of M (equal weight from the two other
layers) to its layer's gap, with inhibition clamped at ≥ 0. The diffusion width 10 µm
is a prior (inhibitors travel a few layer thicknesses).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import colour

H_FLOOR = 1e-9  # lux-s, below any layer's toe
_GRID = np.arange(-9.0, 3.0 + 1e-9, 0.002)


@dataclass(frozen=True)
class Interlayer:
    # M[k][j]: inhibition of layer k (B, G, R) by layer j's extra dye, log10 E per unit dye amount
    matrix: tuple[tuple[float, float, float], ...] = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    sigma_um: float = 10.0
    strength: float = 1.0
    notes: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def active(self) -> bool:
        return self.strength != 0 and bool(np.any(np.asarray(self.matrix) != 0))

    def margin_px(self, pixel_um: float) -> int:
        return int(4.0 * self.sigma_um / pixel_um + 0.5)

    def apply(self, H: np.ndarray, stock: colour.ColourStock, pixel_um: float, mode: str = "reflect") -> np.ndarray:
        """Effective layer exposures (h, w, 3) for layer exposures H (h, w, 3), order B, G, R."""
        from scipy.ndimage import gaussian_filter

        H = np.asarray(H, np.float64)
        if not self.active:
            return H.copy()
        M = np.asarray(self.matrix, float) * self.strength
        le = np.log10(np.maximum(H, H_FLOOR))
        tables = dye_tables(stock)
        own = [np.interp(le[..., j], _GRID, tables[j]) for j in range(3)]
        shift = np.zeros_like(le)
        for k in range(3):
            for j in range(3):
                if j == k or M[k, j] == 0:
                    continue
                excess = own[j] - np.interp(le[..., k], _GRID, tables[j])
                if self.sigma_um > 0:
                    excess = gaussian_filter(excess, self.sigma_um / pixel_um, mode=mode, truncate=4.0)
                shift[..., k] += M[k, j] * excess
        return H * 10.0**-shift  # a zero shift returns H exactly


def dye_tables(stock: colour.ColourStock) -> list[np.ndarray]:
    """Each layer's mean dye amount on a fine log-exposure grid (for interpolation)."""
    key = id(stock)
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = (stock, [np.asarray(stock.layer_amounts(np.stack([_GRID] * 3, axis=-1))[:, j]) for j in range(3)])
    return _CACHE[key][1]


_CACHE: dict = {}

OFF = Interlayer()


def narrow_band_gap(stock: colour.ColourStock, inter: Interlayer, level: float = 0.2, layer: int = 0) -> float:
    """log E by which light exposing ``layer`` alone (0 B, 1 G, 2 R) reaches its Status M
    channel's D-min + ``level`` sooner than white light (positive: narrow-band reads faster),
    with ``inter`` applied. Uniform fields."""
    from scipy.optimize import brentq

    tables = dye_tables(stock)
    fg = stock.fog_grain_amounts()

    def blue(x, white):
        h = np.full((4, 4, 3), 10.0**x)
        if not white:
            h[..., [j for j in range(3) if j != layer]] = H_FLOOR
        le = np.log10(inter.apply(h, stock, 1.0, "wrap")[0, 0])
        c = np.array([np.interp(le[k], _GRID, tables[k]) - fg[k] for k in range(3)])
        return float(colour.status_m_from_amounts(c, film=stock.film)[layer])

    d0 = blue(-9.0, True)
    xw = brentq(lambda x: blue(x, True) - d0 - level, -6.0, 1.0, xtol=1e-7)
    xn = brentq(lambda x: blue(x, False) - d0 - level, -6.0, 1.0, xtol=1e-7)
    return xw - xn


def kodak_gaps(uv_cut_log_e: float = 0.04, film: str = "5219") -> np.ndarray:
    """Kodak's narrow-band gaps, B, G, R (positive: the spectral graph reads faster than the
    white-light curves at D-min + 0.2; Step 10's ``layers.balance_at_reference``). Blue is
    reduced by the part a UV cut explains."""
    from . import layers

    b = layers.balance_at_reference(film=film)
    gaps = np.array([b[k][1] - b[k][0] for k in colour.LAYERS])
    gaps[0] -= uv_cut_log_e
    return gaps


def kodak_gap_preset(stock: colour.ColourStock, gaps=None, level: float = 0.2, sigma_um: float = 10.0) -> Interlayer:
    """Interlayer inhibition sized to Kodak's narrow-band gaps (``kodak_gaps``).

    Narrow-band light for layer k only probes row k of M, so the rows are solved one at a
    time: M_kj = m_k for both other layers j, with m_k ≥ 0 such that ``narrow_band_gap``
    equals the gap. A row whose gap needs m_k < 0 (enhancement, not inhibition) stays 0.
    """
    from scipy.optimize import brentq

    gaps = kodak_gaps(film=stock.film) if gaps is None else np.asarray(gaps, float)

    def row_matrix(k, m):
        return tuple(tuple(m if (i == k and j != k) else 0.0 for j in range(3)) for i in range(3))

    ms, base, got = [], [], []
    for k in range(3):
        g0 = narrow_band_gap(stock, OFF, level, k)
        base.append(g0)
        if gaps[k] <= g0:
            ms.append(0.0)
            got.append(g0)
            continue
        m = brentq(lambda m: narrow_band_gap(stock, Interlayer(row_matrix(k, m), sigma_um), level, k) - gaps[k],
                   0.0, 5.0, xtol=1e-6)
        ms.append(m)
        got.append(float(gaps[k]))
    matrix = tuple(tuple(ms[i] if j != i else 0.0 for j in range(3)) for i in range(3))
    return Interlayer(matrix, sigma_um, notes=dict(
        source="Step 10 narrow-band vs white-light speed gaps (layers.balance_at_reference)", film=stock.film,
        target_gaps=[float(g) for g in gaps], gaps_without_inhibition=base, gaps_reached=got, m=ms, level=level))
