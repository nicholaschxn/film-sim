"""Colour negative development chain (Step 13): layer exposures → effective exposures → dyes.

Order, per point of the frame (each step in physical units, pixels only for filtering):

1. scattering of light in the emulsion (each layer's ``Spread.scatter``, linear);
2. halation: light reflected at the back of the base, added in linear exposure
   (``halation.Halation``; rem-jet by default, so negligible);
3. development adjacency within each layer (``Spread.adjacency``, log exposure);
4. interlayer inhibition between layers (``interlayer.Interlayer``; off by default);
5. development: mean dye amounts from the fitted stock (``mean_dye_amounts``), or grain
   rendered at the effective exposures (``render_colour.render``).

Steps 2 and 4 are unfitted priors (Step 13). Step 14 prints the result on 2383.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import colour, fit_colour, halation as hal, interlayer as il, spread, stocks

STOCK_JSON = stocks.get("5219").data_dir / "stock_fit.json"
MTF_JSON = stocks.get("5219").data_dir / "mtf_fit.json"


def stock_json(film: str = stocks.DEFAULT) -> Path:
    return stocks.get(film).data_dir / "stock_fit.json"


def mtf_json(film: str = stocks.DEFAULT) -> Path:
    return stocks.get(film).data_dir / "mtf_fit.json"


def load_spreads(path: Path = MTF_JSON) -> tuple[spread.Spread, spread.Spread, spread.Spread]:
    """The per-layer spreads fitted to Kodak's MTF curves (B, G, R)."""
    d = json.loads(Path(path).read_text())["layers"]
    return tuple(spread.Spread(tuple(d[k]["scatter_sigma_um"]), tuple(d[k]["scatter_weight"]),
                               d[k]["adjacency_gain"], d[k]["adjacency_sigma_um"]) for k in colour.LAYERS)


@dataclass(frozen=True)
class ColourProcess:
    stock: colour.ColourStock
    spreads: tuple = (spread.NONE, spread.NONE, spread.NONE)
    halation: hal.Halation = field(default_factory=hal.Halation)
    interlayer: il.Interlayer = field(default_factory=il.Interlayer)

    def with_(self, **kw) -> "ColourProcess":
        return replace(self, **kw)

    def margin_px(self, pixel_um: float) -> int:
        """Input pixels needed around a region for its effective exposure to be right."""
        return (max(s.margin_px(pixel_um) for s in self.spreads) + self.halation.margin_px(pixel_um)
                + self.interlayer.margin_px(pixel_um))

    @property
    def film(self) -> str:
        return self.stock.film

    def effective_exposure(self, H: np.ndarray, pixel_um: float, mode: str = "reflect",
                           halation_light: np.ndarray | None = None) -> np.ndarray:
        """Layer exposures (h, w, 3) in reference-equivalent lux-s → the exposures each layer
        develops as (same shape).

        ``halation_light``: the halation light (h, w, 3) computed elsewhere (e.g. on a coarse
        grid over the whole frame, see ``pipeline_colour``); added instead of applying
        ``self.halation`` here.
        """
        H = np.asarray(H, np.float64)
        h1 = np.stack([s.scatter(H[..., k], pixel_um, mode) for k, s in enumerate(self.spreads)], axis=-1)
        if halation_light is None:
            h1 = self.halation.apply(h1, pixel_um, mode)
        else:
            h1 += halation_light
        h2 = np.stack([s.adjacency(h1[..., k], pixel_um, mode) for k, s in enumerate(self.spreads)], axis=-1)
        return self.interlayer.apply(h2, self.stock, pixel_um, mode)

    def mean_dye_amounts(self, H_eff: np.ndarray) -> np.ndarray:
        """Mean dye amounts above the D-min spectrum (no grain) at effective exposures (..., 3)."""
        le = np.log10(np.maximum(np.asarray(H_eff, float), il.H_FLOOR))
        tables = il.dye_tables(self.stock)
        fg = self.stock.fog_grain_amounts()
        return np.stack([np.interp(le[..., k], il._GRID, tables[k]) - fg[k] for k in range(3)], axis=-1)


def load(film: str = stocks.DEFAULT, halation: hal.Halation | None = None,
         interlayer: il.Interlayer | None = None, spreads: bool = True) -> ColourProcess:
    """A colour negative in ECN-2 (``filmsim.stocks`` code): the fitted stock and MTF, with
    Step 13's defaults (rem-jet halation, no interlayer inhibition) unless given."""
    stock = fit_colour.from_json(stock_json(film))
    if stock.film != film:
        raise ValueError(f"{stock_json(film)} holds a fit for {stock.film}, not {film}")
    return ColourProcess(stock, load_spreads(mtf_json(film)) if spreads else (spread.NONE,) * 3,
                         hal.REMJET if halation is None else halation,
                         il.OFF if interlayer is None else interlayer)


def load_5219(halation: hal.Halation | None = None, interlayer: il.Interlayer | None = None,
              spreads: bool = True) -> ColourProcess:
    """VISION3 500T 5219 (``load("5219", ...)``)."""
    return load("5219", halation, interlayer, spreads)
