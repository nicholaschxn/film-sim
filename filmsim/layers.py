"""Three-layer exposure of a colour negative from scene spectra (Step 10).

Each pixel's spectrum comes from ``filmsim.upsample`` (a smooth reflectance lit by the
scene illuminant). The film's three layers integrate it against their spectral
sensitivities S_k(λ) (the datasheet's p.4 graph, digitized in ``data/<stock>/``),
optionally behind a camera filter such as the WRATTEN 2 No. 85 or 80A (``data/filters/``).
Every function takes ``film``, a product code from ``filmsim.stocks`` (default 5219).

Units. Layer exposures are given in **reference-equivalent lux-seconds**: the exposure of
layer k is the photopic exposure of the stock's reference blackbody (3200 K for 5219,
5500 K for 5207: the light its characteristic curves were measured with) that would give
the same layer response,

    H_k = ∫ h(λ) T(λ) S_k(λ) dλ / ρ_k,   ρ_k = ∫ B_ref S_k dλ / ∫ B_ref ȳ dλ.

So layer k's curve can be read directly at H_k, and a grey surface under the reference
light exposes all three layers equally, at its photopic exposure. "Photopic" means the
CIE ȳ used for the camera's XYZ (``filmsim.spectral.cmf_xyz``).

The spectral sensitivity curves stop where the datasheet's graph stops (5219: yellow-forming
370–529 nm, magenta-forming 450–599 nm, cyan-forming 510–680 nm) and are zero beyond.
Filter data cover 400–700 nm and are held constant outside it.

Exposure anchor (as in Step 6): an averaging reflected-light meter reads the frame's
mean photopic Y. ISO 2720 puts that reading at H_m = q·K/EI lux-s, with Kodak's EI for the
reference light: 5219 EI 500 at 3200 K (320 for daylight behind a No. 85); 5207 EI 250 in
daylight (64 for 3200 K behind an 80A).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import datasheet, pipeline, spectral, stocks, units, upsample

FILTER_CSVS = sorted((datasheet.DATA_DIR / "filters").glob("wratten_*_series.csv"))
LAYERS = ("B", "G", "R")  # blue-, green-, red-sensitive = yellow-, magenta-, cyan-forming
_SENS_NAMES = {"B": "yellow_forming", "G": "magenta_forming", "R": "cyan_forming"}
REFERENCE_CCT = stocks.get("5219").reference_cct  # 3200 K (5219; see reference_cct(film))
WL = np.arange(360.0, 830.0 + 0.5, 1.0)


def reference_cct(film: str = stocks.DEFAULT) -> float:
    return stocks.get(film).reference_cct


def datasheet_value(name: str, film: str = stocks.DEFAULT) -> str:
    return stocks.get(film).value(name)


EI_TUNGSTEN = float(datasheet_value("exposure_index_tungsten_3200k"))  # 500 (5219)
EI_DAYLIGHT_85 = float(datasheet_value("exposure_index_daylight_5500k"))  # 320 (5219, with a No. 85)


@lru_cache(maxsize=None)
def _sensitivity_table(film: str = stocks.DEFAULT):
    d = datasheet.load_csv(stocks.get(film).data_dir / "spectral_sensitivity.csv")
    out = {}
    for k, name in _SENS_NAMES.items():
        m = d["layer"] == name
        out[k] = (np.asarray(d["wavelength_nm"][m], float), 10.0 ** np.asarray(d["log_sensitivity"][m], float))
    return out


def layer_sensitivity(wavelength_nm, film: str = stocks.DEFAULT) -> np.ndarray:
    """S_k(λ) in cm²/erg (1 / exposure to reach D-min + 0.2), shape (3, n), order B, G, R."""
    t = _sensitivity_table(film)
    return np.stack([np.interp(wavelength_nm, *t[k], left=0.0, right=0.0) for k in LAYERS])


def filter_transmittance(name: str | None, wavelength_nm) -> np.ndarray:
    """Transmittance of a camera filter (None = no filter), held constant outside its data."""
    wl = np.asarray(wavelength_nm, float)
    if name is None:
        return np.ones_like(wl)
    for path in FILTER_CSVS:
        d = datasheet.load_csv(path)
        m = d["filter"] == str(name)
        if m.any():
            return np.interp(wl, np.asarray(d["wavelength_nm"][m], float), np.asarray(d["transmittance"][m], float))
    raise KeyError(f"no data for filter {name!r}")


def _photopic(wl):
    return spectral.cmf_xyz(wl)[1]


def response_per_lux(spd, wl=WL, filter_name: str | None = None, film: str = stocks.DEFAULT) -> np.ndarray:
    """Layer responses (D-min + 0.2 units) per photopic lux-s of an exposing spectrum.

    The meter reads the light before the filter; the film sees it through the filter.
    1 lux-s = 1/683 J/m² of photopic-weighted energy; 1 J/m² = 1000 erg/cm².
    """
    spd = np.asarray(spd, float)
    lux = units.KM * np.trapezoid(spd * _photopic(wl), wl)  # lux per unit spd
    e = spd * filter_transmittance(filter_name, wl) * 1000.0 / lux  # erg/cm²/nm per lux-s
    return np.trapezoid(layer_sensitivity(wl, film) * e, wl, axis=-1)


@lru_cache(maxsize=None)
def reference_response(film: str = stocks.DEFAULT) -> np.ndarray:
    """ρ_k × const: layer responses per lux-s of the stock's reference blackbody."""
    return response_per_lux(units.blackbody(WL, reference_cct(film)), film=film)


def relative_speed(spd, wl=WL, filter_name: str | None = None, film: str = stocks.DEFAULT) -> np.ndarray:
    """Reference-equivalent lux-s per metered lux-s, per layer (1 for the reference light, no filter)."""
    return response_per_lux(spd, wl, filter_name, film) / reference_response(film)


def iso5800_combination(speeds) -> float:
    """Combine per-layer relative speeds like ISO 5800: geometric mean of green and slowest."""
    s = np.asarray(speeds, float)
    return float(np.sqrt(s[1] * s.min()))


def predicted_ei(spd, wl=WL, filter_name: str | None = None, film: str = stocks.DEFAULT) -> float:
    """Exposure index for this light, from Kodak's EI under the reference light (5219: 500 at
    3200 K; 5207: 250 in daylight) and the spectral sensitivities."""
    return stocks.get(film).ei * iso5800_combination(relative_speed(spd, wl, filter_name, film))


def balance_at_reference(level: float = 0.2, film: str = stocks.DEFAULT) -> dict[str, tuple[float, float]]:
    """Cross-check of two datasheet graphs, per layer: (predicted, read) log10 lux-s at D-min + 0.2.

    predicted: from the spectral sensitivities (absolute: 1 / erg·cm⁻² to reach D-min + 0.2)
    integrated over the reference light; read: where the characteristic curve (measured
    with that light) reaches D-min + 0.2.
    """
    resp = reference_response(film)
    c = datasheet.load_csv(stocks.get(film).data_dir / "characteristic_curves.csv")
    out = {}
    for k, r in zip(LAYERS, resp):
        m = c["layer"] == k
        x = np.asarray(c["log_exposure_lux_s"][m], float)
        y = np.asarray(c["density"][m], float)
        out[k] = (float(-np.log10(r)), float(np.interp(y[0] + level, y, x)))
    return out


def balance_at_3200k(level: float = 0.2) -> dict[str, tuple[float, float]]:
    """``balance_at_reference`` for 5219 (whose reference light is 3200 K)."""
    return balance_at_reference(level, "5219")


# --------------------------------------------------------------------------- per-pixel exposure


@lru_cache(maxsize=16)
def exposure_table(cct_k: float, filter_name: str | None = None, n: int = upsample.GRID_N,
                   film: str = stocks.DEFAULT):
    """(Upsampler, table) for a blackbody scene illuminant: table (3, N, N, 4) holds, per
    node, the three layer exposures in reference-equivalent units and photopic Y, for a
    pixel spectrum with photopic Y scaled like the camera's (white reflectance: Y = 1)."""
    up = upsample.for_blackbody(float(cct_k), n)
    wl = up.wavelengths
    # layer weights normalised so that a reference spectrum of photopic Y = 1 gives 1 per layer
    s = layer_sensitivity(wl, film) * filter_transmittance(filter_name, wl)
    b = units.blackbody(wl, reference_cct(film))
    norm = np.trapezoid(layer_sensitivity(wl, film) * b, wl, axis=-1) / np.trapezoid(_photopic(wl) * b, wl)
    weights = np.vstack([s / norm[:, None], _photopic(wl)[None]])
    return up, up.tabulate(weights)


def scene_cct(img) -> float:
    """Scene illuminant CCT for the upsampler, rounded to 50 K (tables are cached per CCT)."""
    cct = img.neutral_cct_k if getattr(img, "neutral_cct_k", None) else 6504.0
    return float(np.round(cct / 50.0) * 50.0)


def layer_exposure_maps(img, ei: float | None = None, ev: float = 0.0, filter_name: str | None = None,
                        cct_k: float | None = None, step: int = 1, meter_step: int = 4,
                        rows_per_block: int = 256, binning: int = 1,
                        film: str = stocks.DEFAULT) -> tuple[np.ndarray, dict]:
    """Per-pixel layer exposures (H, W, 3) in reference-equivalent lux-s, order B, G, R.
    ``ei`` defaults to Kodak's rating for the stock's reference light.

    The meter reads the frame's mean photopic Y; that reading gets H_m = q·K/EI (ISO 2720),
    times 2^ev. ``step`` subsamples pixels (for previews and tests); ``binning`` averages
    n x n camera pixels first (light is linear, so this is the exposure of the bigger pixel).
    """
    ei = stocks.get(film).ei if ei is None else ei
    cct = scene_cct(img) if cct_k is None else float(cct_k)
    up, table = exposure_table(cct, filter_name, film=film)
    m = (up.rgb_from_xyz @ img.camera_to_xyz).astype(np.float32)  # camera RGB → illuminant-relative RGB
    y_rgb = img.camera_to_xyz[1].astype(np.float32)
    meter = float(np.mean(img.rgb(step=meter_step) @ y_rgb, dtype=np.float64))
    if not meter > 0:
        raise ValueError("frame is black: cannot meter")
    hm = pipeline.metered_exposure(ei)
    scale = np.float32(hm * 2.0**ev / meter)
    h, w = img.shape
    if binning > 1:
        if step != 1:
            raise ValueError("use either step or binning")
        h = h // binning * binning
    block = rows_per_block * step * binning
    out = []
    for r0 in range(0, h, block):
        rgb = img.rgb(rows=slice(r0, min(r0 + block, h)), step=step)
        if binning > 1:
            rgb = pipeline.bin_pixels(rgb, binning)
        rgb = rgb @ m.T
        out.append((up.lookup(table[..., :3], rgb) * scale).astype(np.float32))
    info = dict(film=film, cct_k=cct, filter=filter_name, ei=float(ei), ev=float(ev), meter_reading=meter,
                metered_lux_s=hm, worst_node_de=float(up.residual_de.max()))
    return np.concatenate(out, axis=0), info
