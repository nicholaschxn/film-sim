"""Three-layer exposure of KODAK VISION3 500T 5219 from scene spectra (Step 10).

Each pixel's spectrum comes from ``filmsim.upsample`` (a smooth reflectance lit by the
scene illuminant). The film's three layers integrate it against their spectral
sensitivities S_k(λ) (H-1-5219 p.4, digitized in ``data/vision3_5219/``), optionally
behind a camera filter such as the WRATTEN 2 No. 85 (``data/filters/``).

Units. Layer exposures are given in **3200 K-equivalent lux-seconds**: the exposure of
layer k is the photopic exposure of a 3200 K blackbody that would give the same layer
response,

    H_k = ∫ h(λ) T(λ) S_k(λ) dλ / ρ_k,   ρ_k = ∫ B₃₂₀₀ S_k dλ / ∫ B₃₂₀₀ ȳ dλ.

The datasheet's characteristic curves were measured with 3200 K tungsten, so layer k's
curve can be read directly at H_k. A grey surface under 3200 K exposes all three layers
equally, at its photopic exposure. "Photopic" means the CIE ȳ used for the camera's
XYZ (``filmsim.spectral.cmf_xyz``).

The spectral sensitivity curves stop where the datasheet's graph stops (yellow-forming
370–529 nm, magenta-forming 450–599 nm, cyan-forming 510–680 nm) and are zero beyond.
Filter data cover 400–700 nm and are held constant outside it.

Exposure anchor (as in Step 6): an averaging reflected-light meter reads the frame's
mean photopic Y. ISO 2720 puts that reading at H_m = q·K/EI lux-s. EI 500 is Kodak's
rating for 3200 K, and 320 for daylight behind a No. 85.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import datasheet, pipeline, spectral, units, upsample

STOCK_DIR = datasheet.DATA_DIR / "vision3_5219"
FILTER_CSV = datasheet.DATA_DIR / "filters" / "wratten_85_series.csv"
LAYERS = ("B", "G", "R")  # blue-, green-, red-sensitive = yellow-, magenta-, cyan-forming
_SENS_NAMES = {"B": "yellow_forming", "G": "magenta_forming", "R": "cyan_forming"}
REFERENCE_CCT = 3200.0
WL = np.arange(360.0, 830.0 + 0.5, 1.0)


def datasheet_value(name: str) -> str:
    d = datasheet.load_csv(STOCK_DIR / "datasheet_values.csv")
    return str(d["value"][list(d["name"]).index(name)])


EI_TUNGSTEN = float(datasheet_value("exposure_index_tungsten_3200k"))  # 500
EI_DAYLIGHT_85 = float(datasheet_value("exposure_index_daylight_5500k"))  # 320, with a No. 85


@lru_cache(maxsize=None)
def _sensitivity_table():
    d = datasheet.load_csv(STOCK_DIR / "spectral_sensitivity.csv")
    out = {}
    for k, name in _SENS_NAMES.items():
        m = d["layer"] == name
        out[k] = (np.asarray(d["wavelength_nm"][m], float), 10.0 ** np.asarray(d["log_sensitivity"][m], float))
    return out


def layer_sensitivity(wavelength_nm) -> np.ndarray:
    """S_k(λ) in cm²/erg (1 / exposure to reach D-min + 0.2), shape (3, n), order B, G, R."""
    t = _sensitivity_table()
    return np.stack([np.interp(wavelength_nm, *t[k], left=0.0, right=0.0) for k in LAYERS])


def filter_transmittance(name: str | None, wavelength_nm) -> np.ndarray:
    """Transmittance of a camera filter (None = no filter), held constant outside its data."""
    wl = np.asarray(wavelength_nm, float)
    if name is None:
        return np.ones_like(wl)
    d = datasheet.load_csv(FILTER_CSV)
    m = d["filter"] == str(name)
    if not m.any():
        raise KeyError(f"no data for filter {name!r}")
    return np.interp(wl, np.asarray(d["wavelength_nm"][m], float), np.asarray(d["transmittance"][m], float))


def _photopic(wl):
    return spectral.cmf_xyz(wl)[1]


def response_per_lux(spd, wl=WL, filter_name: str | None = None) -> np.ndarray:
    """Layer responses (D-min + 0.2 units) per photopic lux-s of an exposing spectrum.

    The meter reads the light before the filter; the film sees it through the filter.
    1 lux-s = 1/683 J/m² of photopic-weighted energy; 1 J/m² = 1000 erg/cm².
    """
    spd = np.asarray(spd, float)
    lux = units.KM * np.trapezoid(spd * _photopic(wl), wl)  # lux per unit spd
    e = spd * filter_transmittance(filter_name, wl) * 1000.0 / lux  # erg/cm²/nm per lux-s
    return np.trapezoid(layer_sensitivity(wl) * e, wl, axis=-1)


@lru_cache(maxsize=None)
def reference_response() -> np.ndarray:
    """ρ_k × const: layer responses per lux-s of the 3200 K blackbody."""
    return response_per_lux(units.blackbody(WL, REFERENCE_CCT))


def relative_speed(spd, wl=WL, filter_name: str | None = None) -> np.ndarray:
    """3200 K-equivalent lux-s per metered lux-s, per layer (1 for 3200 K, no filter)."""
    return response_per_lux(spd, wl, filter_name) / reference_response()


def iso5800_combination(speeds) -> float:
    """Combine per-layer relative speeds like ISO 5800: geometric mean of green and slowest."""
    s = np.asarray(speeds, float)
    return float(np.sqrt(s[1] * s.min()))


def predicted_ei(spd, wl=WL, filter_name: str | None = None) -> float:
    """Exposure index for this light, from EI 500 at 3200 K and the spectral sensitivities."""
    return EI_TUNGSTEN * iso5800_combination(relative_speed(spd, wl, filter_name))


def balance_at_3200k(level: float = 0.2) -> dict[str, tuple[float, float]]:
    """Cross-check of two datasheet graphs, per layer: (predicted, read) log10 lux-s at D-min + 0.2.

    predicted: from the spectral sensitivities (absolute: 1 / erg·cm⁻² to reach D-min + 0.2)
    integrated over 3200 K light; read: where the 3200 K characteristic curve reaches
    D-min + 0.2.
    """
    resp = reference_response()
    c = datasheet.load_csv(STOCK_DIR / "characteristic_curves.csv")
    out = {}
    for k, r in zip(LAYERS, resp):
        m = c["layer"] == k
        x = np.asarray(c["log_exposure_lux_s"][m], float)
        y = np.asarray(c["density"][m], float)
        out[k] = (float(-np.log10(r)), float(np.interp(y[0] + level, y, x)))
    return out


# --------------------------------------------------------------------------- per-pixel exposure


@lru_cache(maxsize=16)
def exposure_table(cct_k: float, filter_name: str | None = None, n: int = upsample.GRID_N):
    """(Upsampler, table) for a blackbody scene illuminant: table (3, N, N, 4) holds, per
    node, the three layer exposures in 3200 K-equivalent units and photopic Y, for a
    pixel spectrum with photopic Y scaled like the camera's (white reflectance: Y = 1)."""
    up = upsample.for_blackbody(float(cct_k), n)
    wl = up.wavelengths
    # layer weights normalised so that a 3200 K spectrum of photopic Y = 1 gives 1 per layer
    s = layer_sensitivity(wl) * filter_transmittance(filter_name, wl)
    b = units.blackbody(wl, REFERENCE_CCT)
    norm = np.trapezoid(layer_sensitivity(wl) * b, wl, axis=-1) / np.trapezoid(_photopic(wl) * b, wl)
    weights = np.vstack([s / norm[:, None], _photopic(wl)[None]])
    return up, up.tabulate(weights)


def scene_cct(img) -> float:
    """Scene illuminant CCT for the upsampler, rounded to 50 K (tables are cached per CCT)."""
    cct = img.neutral_cct_k if getattr(img, "neutral_cct_k", None) else 6504.0
    return float(np.round(cct / 50.0) * 50.0)


def layer_exposure_maps(img, ei: float = EI_TUNGSTEN, ev: float = 0.0, filter_name: str | None = None,
                        cct_k: float | None = None, step: int = 1, meter_step: int = 4,
                        rows_per_block: int = 256, binning: int = 1) -> tuple[np.ndarray, dict]:
    """Per-pixel layer exposures (H, W, 3) in 3200 K-equivalent lux-s, order B, G, R.

    The meter reads the frame's mean photopic Y; that reading gets H_m = q·K/EI (ISO 2720),
    times 2^ev. ``step`` subsamples pixels (for previews and tests); ``binning`` averages
    n x n camera pixels first (light is linear, so this is the exposure of the bigger pixel).
    """
    cct = scene_cct(img) if cct_k is None else float(cct_k)
    up, table = exposure_table(cct, filter_name)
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
    info = dict(cct_k=cct, filter=filter_name, ei=float(ei), ev=float(ev), meter_reading=meter,
                metered_lux_s=hm, worst_node_de=float(up.residual_de.max()))
    return np.concatenate(out, axis=0), info
