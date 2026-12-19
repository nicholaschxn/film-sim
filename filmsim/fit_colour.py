"""Fit a colour stock (``filmsim.colour``) to its characteristic and granularity curves (5219, 5207).

All three layers are fitted jointly, because each Status M channel mixes all three dyes
(the unwanted absorptions). Two kinds of residual:

* **Tone** (Step 11): Status M B/G/R density vs. log E, in density units.
* **Grain** (Step 12): Status M B/G/R RMS granularity (48 µm aperture), as
  ``GRAIN_WEIGHT × ln(model / Kodak)``. Kodak's granularity axis is relative; it is
  placed on log E by the offset that best matches its density curves to the
  characteristic curves (``grain_offset``).

Each layer has two crystal populations, read as its fast and slow sublayers. They are
"coverage" sublayers (``model.Development.coverage_density``): a point covered by at
least one developed dye cloud of sublayer p has density D_p, and further clouds add
nothing, because the sublayer's coupler is used up locally (coupler starvation). This is
what makes Kodak's granularity fall at high density. Overlapping clouds that simply add
can only make granularity rise.

Per layer, fitted: for each sublayer, crystal density, threshold median and spread, and
cover density D_p; base + fog density; and, with grain, the two crystal radii and the
fraction of fast crystals that develop as fog. Fixed priors: radius ln-sd 0.30, quantum
efficiency 0.3 (only threshold / efficiency is identifiable) and the dye-cloud radius
ratio 1.3 (only radius × ratio is identifiable).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import colour, model, stocks
from .datasheet import load_csv

GRAIN_WEIGHT = 0.4  # a 10% granularity error weighs like a 0.04 D density error
GRAIN_THREADS = 4


@dataclass
class LayerPrior:
    radius_median: tuple[float, float] = (0.50, 0.25)  # µm; starting values when grain is fitted
    radius_sigma: float = 0.30
    quantum_efficiency: float = 0.3
    cloud_radius_ratio: float = 1.3  # dye-cloud radius / crystal radius
    density0: tuple[float, float] = (1.5, 15.0)
    threshold0: tuple[float, float] = (15.0, 200.0)
    threshold_sigma0: tuple[float, float] = (1.0, 2.8)
    cover_density0: tuple[float, float] = (0.6, 2.5)
    fog0: float = 0.01
    fog_fraction0: float = 0.01


@dataclass
class ColourFitConfig:
    priors: tuple[LayerPrior, LayerPrior, LayerPrior] = (LayerPrior(), LayerPrior(), LayerPrior())
    film: str = "5219"  # product code (filmsim.stocks); sets the files and units below when they are None
    data_file: str | None = None  # default <film dir>/characteristic_curves.csv
    grain_file: str | None = None  # default <film dir>/rms_granularity.csv
    log_exposure_range: tuple[float, float] = (-4.0, 1.0)  # the whole graph
    fit_grain: bool = True
    fix_cover_density: float | None = None  # hold every sublayer's cover density fixed (stage 1)
    grain_step: float = 0.1  # spacing of the granularity points used (log rel. E)
    aperture_um: float = 48.0  # H-1-5219 and H-1-5207 p.3
    linear_grain: bool = False  # linearised Status M granularity (fast; stage 2 of fit_stock)
    n_quad: int = 32
    photons_per_um2_per_lux_s: float | None = None  # default: the film's reference light

    def __post_init__(self):
        st = stocks.get(self.film)
        if self.data_file is None:
            self.data_file = f"{st.directory}/characteristic_curves.csv"
        if self.grain_file is None:
            self.grain_file = f"{st.directory}/rms_granularity.csv"
        if self.photons_per_um2_per_lux_s is None:
            self.photons_per_um2_per_lux_s = st.photons_per_um2_per_lux_s


@dataclass
class ColourFitResult:
    stock: colour.ColourStock
    config: ColourFitConfig
    x: np.ndarray
    max_abs_error: dict = field(default_factory=dict)
    rms_error: dict = field(default_factory=dict)
    grain_max_rel_error: dict = field(default_factory=dict)
    grain_rms_rel_error: dict = field(default_factory=dict)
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


def grain_offset(cfg: ColourFitConfig) -> float:
    """log E = log rel. E + offset: one offset for all three channels (one exposure axis),
    minimizing the RMS mismatch of the granularity graph's density curves."""
    g, c = load_csv(cfg.grain_file), load_curves(cfg)
    offs = np.arange(-4.5, -3.0, 0.001)
    err = np.zeros(offs.shape)
    for ch in colour.LAYERS:
        m = (g["layer"] == ch) & (g["quantity"] == "density")
        x, y = np.asarray(g["log_relative_exposure"][m], float), np.asarray(g["value"][m], float)
        xc, yc = c[ch]
        for i, o in enumerate(offs):
            ok = (x + o > xc[0]) & (x + o < xc[-1])
            err[i] += np.sum((np.interp(x[ok] + o, xc, yc) - y[ok]) ** 2)
    return float(offs[np.argmin(err)])


def load_grain(cfg: ColourFitConfig) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(log E points, {channel: Kodak σ_D at them}) on a common grid inside both graphs."""
    g = load_csv(cfg.grain_file)
    off = grain_offset(cfg)
    curves = {}
    for ch in colour.LAYERS:
        m = (g["layer"] == ch) & (g["quantity"] == "sigma_d")
        curves[ch] = (np.asarray(g["log_relative_exposure"][m], float), np.asarray(g["value"][m], float))
    lo = max(v[0][0] for v in curves.values())
    hi = min(v[0][-1] for v in curves.values())
    hi = min(hi, cfg.log_exposure_range[1] - off)
    rel = np.arange(np.ceil(lo / cfg.grain_step) * cfg.grain_step, hi + 1e-9, cfg.grain_step)
    return rel + off, {ch: np.interp(rel, *curves[ch]) for ch in colour.LAYERS}


# ----------------------------------------------------------------- parameter vector


def _specs(cfg: ColourFitConfig):
    specs = []
    for layer, pr in zip(colour.LAYERS, cfg.priors):
        for p in range(2):
            specs += [(f"{layer}.ln_density[{p}]", np.log(pr.density0[p]), np.log(1e-3), np.log(1e4)),
                      (f"{layer}.ln_threshold[{p}]", np.log(pr.threshold0[p]), np.log(0.5), np.log(1e7)),
                      (f"{layer}.ln_threshold_sigma[{p}]", np.log(pr.threshold_sigma0[p]), np.log(0.02), np.log(6.0))]
            if cfg.fix_cover_density is None:
                specs.append((f"{layer}.ln_cover_density[{p}]", np.log(pr.cover_density0[p]), np.log(0.02),
                              np.log(8.0)))
        specs.append((f"{layer}.fog", pr.fog0, 0.0, 0.5))
        if cfg.fit_grain:
            specs += [(f"{layer}.ln_radius[{p}]", np.log(pr.radius_median[p]), np.log(0.05), np.log(3.0))
                      for p in range(2)]
            specs.append((f"{layer}.fog_fraction", pr.fog_fraction0, 0.0, 0.3))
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
        radii = [np.exp(v[f"{layer}.ln_radius[{p}]"]) if cfg.fit_grain else pr.radius_median[p] for p in range(2)]
        pops = tuple(model.GrainPopulation(np.exp(v[f"{layer}.ln_density[{p}]"]), radii[p], pr.radius_sigma,
                                           pr.quantum_efficiency, np.exp(v[f"{layer}.ln_threshold_sigma[{p}]"]))
                     for p in range(2))
        fog_fraction = (v[f"{layer}.fog_fraction"], 0.0) if cfg.fit_grain else ()
        dev = model.Development(colour.PROCESS_TIME_MIN,
                                tuple(float(np.exp(v[f"{layer}.ln_threshold[{p}]"])) for p in range(2)),
                                pr.cloud_radius_ratio, v[f"{layer}.fog"], fog_fraction=fog_fraction,
                                coverage_density=tuple(
                                    float(cfg.fix_cover_density if cfg.fix_cover_density is not None
                                          else np.exp(v[f"{layer}.ln_cover_density[{p}]"])) for p in range(2)))
        layers.append(model.Stock(pops, (dev,), cfg.photons_per_um2_per_lux_s))
    return colour.ColourStock(tuple(layers), film=cfg.film)


# ----------------------------------------------------------------- residuals


def predict(stock: colour.ColourStock, curves, n_quad: int) -> dict[str, np.ndarray]:
    """Model Status M density of each channel at its curve's log E points."""
    return {ch: colour.neutral_status_m(curves[ch][0], stock, n_quad)[:, j] for j, ch in enumerate(colour.LAYERS)}


def predict_grain(stock: colour.ColourStock, le, cfg: ColourFitConfig, n_quad: int = 24, n_d: int = 101):
    """Model Status M σ_D, shape (len(le), 3). Points are independent; threads share them
    (NumPy releases the GIL in the large array operations)."""
    from concurrent.futures import ThreadPoolExecutor

    if cfg.linear_grain:
        return np.array([colour.channel_granularity_linear(x, stock, cfg.aperture_um, n_quad, 801) for x in le])
    with ThreadPoolExecutor(GRAIN_THREADS) as ex:
        return np.array(list(ex.map(lambda x: colour.channel_granularity(x, stock, cfg.aperture_um, n_quad, n_d), le)))


def residuals(x, cfg: ColourFitConfig, curves, grain=None, n_quad=None):
    stock = unpack(x, cfg)
    pred = predict(stock, curves, n_quad or cfg.n_quad)
    r = [pred[ch] - curves[ch][1] for ch in colour.LAYERS]
    if cfg.fit_grain:
        le, kodak = grain
        g = predict_grain(stock, le, cfg)
        r += [GRAIN_WEIGHT * np.log(g[:, j] / kodak[ch]) for j, ch in enumerate(colour.LAYERS)]
    return np.concatenate(r)


def fit(cfg: ColourFitConfig | None = None, x0=None, verbose: int = 0, max_nfev: int = 3000) -> ColourFitResult:
    cfg = cfg or ColourFitConfig()
    curves = load_curves(cfg)
    grain = load_grain(cfg) if cfg.fit_grain else None
    start, lo, hi = initial_vector(cfg)
    if x0 is not None:
        start = np.clip(np.asarray(x0, float), lo + 1e-9, hi - 1e-9)
    sol = least_squares(residuals, start, bounds=(lo, hi), args=(cfg, curves, grain), x_scale="jac",
                        method="trf", verbose=verbose, max_nfev=max_nfev)
    return evaluate(sol.x, cfg, curves, grain, cost=float(sol.cost), nfev=int(sol.nfev))


def fit_stock(cfg: ColourFitConfig | None = None, verbose: int = 0) -> ColourFitResult:
    """The full fit, from fixed starting values in three stages.

    1. Tone only, with every cover density fixed at 6 (dense covers behave like the
       Step 11 overlapping opaque clouds) and the priors' radii: converges in seconds.
    2. Tone and grain together with the linearised granularity (fast), starting from
       stage 1 with no fog grains. This finds the basin in which blue's toe grain comes
       from fog grains; the exact form started from stage 1 settles elsewhere (blue
       granularity 30% RMS off).
    3. Tone and grain with the exact granularity, starting from stage 2.
    """
    import dataclasses

    cfg = cfg or ColourFitConfig()
    cfg1 = dataclasses.replace(cfg, fit_grain=False, fix_cover_density=6.0)
    r1 = fit(cfg1, verbose=verbose)
    v = dict(zip(parameter_names(cfg1), r1.x))
    start, _, _ = initial_vector(cfg)
    x0 = np.array([v.get(n, np.log(6.0) if "ln_cover_density" in n else 0.0 if "fog_fraction" in n else s0)
                   for n, s0 in zip(parameter_names(cfg), start)])
    r2 = fit(dataclasses.replace(cfg, linear_grain=True), x0=x0, verbose=verbose, max_nfev=400)
    if cfg.linear_grain:
        return r2
    return fit(cfg, x0=r2.x, verbose=verbose, max_nfev=400)


def evaluate(x, cfg: ColourFitConfig, curves=None, grain=None, n_quad: int = 64, cost: float = 0.0,
             nfev: int = 0) -> ColourFitResult:
    curves = curves or load_curves(cfg)
    stock = unpack(x, cfg)
    res = ColourFitResult(stock, cfg, np.asarray(x, float), cost=cost, nfev=nfev)
    pred = predict(stock, curves, n_quad)
    for ch in colour.LAYERS:
        err = pred[ch] - curves[ch][1]
        res.max_abs_error[ch] = float(np.max(np.abs(err)))
        res.rms_error[ch] = float(np.sqrt(np.mean(err**2)))
    if cfg.fit_grain:
        le, kodak = grain or load_grain(cfg)
        g = predict_grain(stock, le, cfg, 48, 801)
        for j, ch in enumerate(colour.LAYERS):
            rel = g[:, j] / kodak[ch] - 1.0
            res.grain_max_rel_error[ch] = float(np.max(np.abs(rel)))
            res.grain_rms_rel_error[ch] = float(np.sqrt(np.mean(rel**2)))
    return res


# ----------------------------------------------------------------- persistence


def to_json(res: ColourFitResult, path: Path, extra: dict | None = None):
    cfg = res.config
    st = stocks.get(cfg.film)
    doc = {
        "film": cfg.film,
        "model": "filmsim.colour (three grain layers of two coverage sublayers forming dyes; Status M from the "
                 "dye spectra)",
        "fitted_to": [cfg.data_file] + ([cfg.grain_file] if cfg.fit_grain else []),
        "source": f"{st.publication}, Sensitometric Curves and Diffuse rms Granularity Curves "
                  "p.3, Spectral Dye Density p.4; Status M from ANSI/ISO 5-3-1995 Table 4",
        "fit_conditions": f"ECN-2; {st.sensitometry}; Status M densitometry; granularity through a 48 um "
                          "aperture",
        "log_exposure_units": f"log10 {st.reference_cct:.0f} K-equivalent lux-s (filmsim.layers)",
        "photons_per_um2_per_lux_s": cfg.photons_per_um2_per_lux_s,
        "fixed": {layer: {"radius_sigma": pr.radius_sigma, "quantum_efficiency": pr.quantum_efficiency,
                          "cloud_radius_ratio": pr.cloud_radius_ratio,
                          **({} if cfg.fit_grain else {"radius_median_um": list(pr.radius_median)})}
                  for layer, pr in zip(colour.LAYERS, cfg.priors)},
        "layers": {layer: {"populations": [asdict(p) for p in s.populations],
                           "development": asdict(s.developments[0])}
                   for layer, s in zip(colour.LAYERS, res.stock.layers)},
        "max_abs_density_error": res.max_abs_error,
        "rms_density_error": res.rms_error,
        "granularity_max_rel_error": res.grain_max_rel_error,
        "granularity_rms_rel_error": res.grain_rms_rel_error,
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
        dv = d["development"]
        dev = model.Development(**{**dv, **{k: tuple(dv[k]) for k in ("threshold_median", "fog_fraction",
                                                                       "coverage_density") if k in dv}})
        layers.append(model.Stock(pops, (dev,), doc["photons_per_um2_per_lux_s"]))
    return colour.ColourStock(tuple(layers), film=doc.get("film", "5219"))
