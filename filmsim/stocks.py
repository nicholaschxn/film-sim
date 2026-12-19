"""Colour negative stocks the pipeline knows, by Kodak product code.

Each stock's data live in ``data/<directory>/``: the digitized datasheet curves, the
datasheet's scalar values (``datasheet_values.csv``) and the fits (``stock_fit.json``,
``mtf_fit.json``).

Every stock is characterized under its own **reference illuminant**: the light its
characteristic curves were measured with (rule 5: the measuring conditions are part of the
stock). Layer exposures are in reference-equivalent lux-s (``filmsim.layers``): a grey
under the reference illuminant exposes all three layers equally, at its photopic exposure,
so each layer's curve is read at its own exposure directly. Kodak's speed rating for that
illuminant anchors the exposure (``ei``); the rating for the other illuminant, behind the
datasheet's conversion filter, is the speed check (``check``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import datasheet, units


@dataclass(frozen=True)
class NegativeStock:
    code: str  # Kodak's 35 mm product code, e.g. "5219"
    name: str
    directory: str  # under data/
    reference_cct: float  # K: blackbody standing in for the sensitometric illuminant
    ei_key: str  # datasheet_values.csv entry for the EI under the reference illuminant
    check_cct: float  # the datasheet's other rated illuminant ...
    check_filter: str  # ... behind this camera filter (data/filters/)
    check_ei_key: str  # ... and its EI entry
    publication: str
    sensitometry: str  # the characteristic curves' exposure, for provenance strings

    @property
    def data_dir(self) -> Path:
        return datasheet.DATA_DIR / self.directory

    def value(self, name: str) -> str:
        d = datasheet.load_csv(self.data_dir / "datasheet_values.csv")
        return str(d["value"][list(d["name"]).index(name)])

    @property
    def ei(self) -> float:
        """Kodak's exposure index under the reference illuminant, no filter."""
        return float(self.value(self.ei_key))

    @property
    def check_ei(self) -> float:
        return float(self.value(self.check_ei_key))

    @property
    def photons_per_um2_per_lux_s(self) -> float:
        """Photons per µm² per lux-s of the reference illuminant (``filmsim.units``)."""
        return units.photons_per_um2_per_lux_s(self.reference_cct)


NEGATIVES = {
    "5219": NegativeStock(
        "5219", "KODAK VISION3 500T 5219", "vision3_5219", 3200.0, "exposure_index_tungsten_3200k",
        5500.0, "85", "exposure_index_daylight_5500k",
        'KODAK Publication H-1-5219 (March 2022)', "3200 K tungsten, 1/50 s"),
    "5207": NegativeStock(
        "5207", "KODAK VISION3 250D 5207", "vision3_5207", 5500.0, "exposure_index_daylight_5500k",
        3200.0, "80A", "exposure_index_tungsten_3200k",
        'KODAK Publication H-1-5207 (March 2022)', "5500 K daylight, 1/50 s"),
}
DEFAULT = "5219"


@lru_cache(maxsize=None)
def get(code: str = DEFAULT) -> NegativeStock:
    try:
        return NEGATIVES[str(code)]
    except KeyError:
        raise KeyError(f"unknown colour negative {code!r}; known: {', '.join(NEGATIVES)}") from None
