"""Fit the colour tone model (``filmsim.colour``) to the 5219 Status M characteristic curves.

The three layers are fitted jointly. Each channel's Status M density mixes all three
dyes (the unwanted absorptions), so no channel can be fitted on its own.

Per layer, fitted: crystal density, threshold median and threshold spread for each of
two populations, plus the fog dye amount. Fixed priors, as in Step 2 (``filmsim.fit``):
crystal radii and spread, quantum efficiency, and the dye-cloud radius ratio. Only
density × ratio² and threshold / efficiency are identifiable from mean density. Step 12
sets the size scale from Kodak's granularity, which leaves the tone curves unchanged.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import colour, model, units
from .datasheet import load_csv


@dataclass
class LayerPrior:
    radius_median: tuple[float, float] = (0.50, 0.25)  # µm, placeholders (Step 12 sets the scale)
    radius_sigma: float = 0.30
    quantum_efficiency: float = 0.3
    cloud_radius_ratio: float = 1.3  # dye-cloud radius / crystal radius (only density x ratio² matters here)
    density0: tuple[float, float] = (0.5, 8.0)
    threshold0: tuple[float, float] = (20.0, 70.0)
    threshold_sigma0: tuple[float, float] = (0.5, 1.5)
    fog0: float = 0.02


@dataclass
class ColourFitConfig:
    priors: tuple[LayerPrior, LayerPrior, LayerPrior] = (LayerPrior(), LayerPrior(), LayerPrior())
    data_file: str = "vision3_5219/characteristic_curves.csv"
    log_exposure_range: tuple[float, float] = (-4.0, 1.0)  # the whole graph
    n_quad: int = 32
    photons_per_um2_per_lux_s: float = units.PHOTONS_PER_UM2_PER_LUX_S_TUNGSTEN


@dataclass
class ColourFitResult:
    stock: colour.ColourStock
    config: ColourFitConfig
    x: np.ndarray
    max_abs_error: dict = field(default_factory=dict)
    rms_error: dict = field(default_factory=dict)
    cost: float = 0.0
    nfev: int = 0


def load_curves(cfg: ColourFitConfig) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{channel: (log E, Status M density)} for B, G, R."""
    c = load_csv(cfg.data_file)
    lo, hi = cfg.log_exposure_range
    out = {}
    for ch in colour.LAYERS:
        m = (c["layer"] == ch) & (c["log_exposure_lux_s"] >= lo) & (c["log_exposure_lux_s"] <= hi)
        out[ch] = (np.asarray(c["log_exposure_lux_s"][m], float), np.asarray(c["density"][m], float))
    return out


def _specs(cfg: ColourFitConfig):
    specs = []
    for k, (layer, pr) in enumerate(zip(colour.LAYERS, cfg.priors)):
        for p in range(2):
            specs += [(f"{layer}.ln_density[{p}]", np.log(pr.density0[p]), np.log(1e-3), np.log(1e3)),
                      (f"{layer}.ln_threshold[{p}]", np.log(pr.threshold0[p]), np.log(0.5), np.log(1e6)),
                      (f"{layer}.ln_threshold_sigma[{p}]", np.log(pr.threshold_sigma0[p]), np.log(0.02), np.log(6.0))]
        specs.append((f"{layer}.fog", pr.fog0, 0.0, 0.5))
    return specs


def parameter_names(cfg: ColourFitConfig) -> list[str]:
    return [s[0] for s in _specs(cfg)]


def initial_vector(cfg: ColourFitConfig):
    specs = _specs(cfg)
    return tuple(np.array([s[i] for s in specs], float) for i in (1, 2, 3))


def unpack(x, cfg: ColourFitConfig) -> colour.ColourStock:
    v = dict(zip(parameter_names(cfg), map(float, x)))
    layers = []
    for layer, pr in zip(colour.LAYERS, cfg.priors):
        pops = tuple(model.GrainPopulation(np.exp(v[f"{layer}.ln_density[{p}]"]), pr.radius_median[p],
                                           pr.radius_sigma, pr.quantum_efficiency,
                                           np.exp(v[f"{layer}.ln_threshold_sigma[{p}]"])) for p in range(2))
        dev = model.Development(colour.PROCESS_TIME_MIN,
                                tuple(float(np.exp(v[f"{layer}.ln_threshold[{p}]"])) for p in range(2)),
                                pr.cloud_radius_ratio, v[f"{layer}.fog"])
        layers.append(model.Stock(pops, (dev,), cfg.photons_per_um2_per_lux_s))
    return colour.ColourStock(tuple(layers))


def predict(stock: colour.ColourStock, curves, n_quad: int) -> dict[str, np.ndarray]:
    """Model Status M density of each channel at its curve's log E points."""
    out = {}
    for j, ch in enumerate(colour.LAYERS):
        out[ch] = colour.neutral_status_m(curves[ch][0], stock, n_quad)[:, j]
    return out


def residuals(x, cfg: ColourFitConfig, curves, n_quad=None):
    pred = predict(unpack(x, cfg), curves, n_quad or cfg.n_quad)
    return np.concatenate([pred[ch] - curves[ch][1] for ch in colour.LAYERS])


def fit(cfg: ColourFitConfig | None = None, x0=None, verbose: int = 0, max_nfev: int = 3000) -> ColourFitResult:
    cfg = cfg or ColourFitConfig()
    curves = load_curves(cfg)
    start, lo, hi = initial_vector(cfg)
    if x0 is not None:
        start = np.clip(np.asarray(x0, float), lo + 1e-9, hi - 1e-9)
    sol = least_squares(residuals, start, bounds=(lo, hi), args=(cfg, curves), x_scale="jac",
                        method="trf", verbose=verbose, max_nfev=max_nfev)
    return evaluate(sol.x, cfg, curves, cost=float(sol.cost), nfev=int(sol.nfev))


def evaluate(x, cfg: ColourFitConfig, curves=None, n_quad: int = 64, cost: float = 0.0,
             nfev: int = 0) -> ColourFitResult:
    curves = curves or load_curves(cfg)
    stock = unpack(x, cfg)
    res = ColourFitResult(stock, cfg, np.asarray(x, float), cost=cost, nfev=nfev)
    pred = predict(stock, curves, n_quad)
    for ch in colour.LAYERS:
        err = pred[ch] - curves[ch][1]
        res.max_abs_error[ch] = float(np.max(np.abs(err)))
        res.rms_error[ch] = float(np.sqrt(np.mean(err**2)))
    return res


def to_json(res: ColourFitResult, path: Path, extra: dict | None = None):
    cfg = res.config
    doc = {
        "model": "filmsim.colour (three Boolean grain layers forming dyes; Status M from the dye spectra)",
        "fitted_to": cfg.data_file,
        "source": "KODAK Publication H-1-5219 (March 2022), Sensitometric Curves p.3, Spectral Dye Density p.4; "
                  "Status M from ANSI/ISO 5-3-1995 Table 4",
        "fit_conditions": "ECN-2; 3200 K tungsten, 1/50 s; Status M densitometry",
        "log_exposure_units": "log10 3200 K-equivalent lux-s (filmsim.layers)",
        "photons_per_um2_per_lux_s": cfg.photons_per_um2_per_lux_s,
        "fixed": {layer: {"radius_median_um": list(pr.radius_median), "radius_sigma": pr.radius_sigma,
                          "quantum_efficiency": pr.quantum_efficiency,
                          "cloud_radius_ratio": pr.cloud_radius_ratio}
                  for layer, pr in zip(colour.LAYERS, cfg.priors)},
        "layers": {layer: {"populations": [asdict(p) for p in s.populations],
                           "development": asdict(s.developments[0])}
                   for layer, s in zip(colour.LAYERS, res.stock.layers)},
        "max_abs_density_error": res.max_abs_error,
        "rms_density_error": res.rms_error,
        "parameter_vector": dict(zip(parameter_names(cfg), map(float, res.x))),
    }
    if extra:
        doc["checks"] = extra
    Path(path).write_text(json.dumps(doc, indent=2) + "\n")


def from_json(path: Path) -> colour.ColourStock:
    doc = json.loads(Path(path).read_text())
    layers = []
    for layer in colour.LAYERS:
        d = doc["layers"][layer]
        pops = tuple(model.GrainPopulation(**p) for p in d["populations"])
        dev = model.Development(**{**d["development"], "threshold_median": tuple(d["development"]["threshold_median"])})
        layers.append(model.Stock(pops, (dev,), doc["photons_per_um2_per_lux_s"]))
    return colour.ColourStock(tuple(layers))
