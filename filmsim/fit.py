"""Fit the analytic tone model (model.py) to digitized characteristic curves.

All development times are fitted jointly:

* shared across development times (emulsion properties), per grain population:
  crystal density rho, quantum efficiency q, threshold spread sigma_k;
* per development time: median photon threshold k_med(t) for each population, the
  developed-radius ratio g(t), and base + fog D_min(t).

Some parameters cannot be identified from mean density alone, and these are held
fixed (``FIXED``):

* crystal size (median radius, ln-sd) mostly trades off against q and sigma_k;
* quantum efficiency q trades off against the threshold k_med: only their ratio is
  pinned down once thresholds are large enough that Poisson noise is negligible
  (left free, q runs to its bound of 1 with the fit unchanged);
* rho and g only appear as the product rho * g^2, so g is fixed at the reference
  development time and only the *ratio* g(t)/g(t_ref) is fitted.

Step 7 pinned the crystal-size scale with Kodak's RMS granularity (the tone fit is
unchanged by it to 0.0002 D); the size ratio, spread, q and g(t_ref) remain priors.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import model
from .datasheet import load_csv


@dataclass
class PopulationPrior:
    radius_median: float  # µm (fixed)
    radius_sigma: float  # ln-sd (fixed)
    density0: float  # starting values for the fitted parameters
    q0: float
    sigma_k0: float
    k_med0: float
    q_fixed: float | None = None  # hold quantum efficiency fixed (it trades off against k_med)


@dataclass
class FitConfig:
    times: tuple[float, ...] = (4.0, 5.0, 6.5, 9.0, 12.0)
    reference_time: float = 6.5
    developed_radius_ratio_ref: float = 1.3  # g at the reference time (fixed)
    # Two blended crystal populations (fast/large + slow/small). Quantum efficiency and the
    # size *ratio* and spread are fixed priors (see module docstring). The size scale is set
    # by Kodak's RMS granularity (Step 7): the Step 2 placeholders 0.50 / 0.25 µm times
    # 0.6819, from scripts/calibrate_granularity_5222.py (granularity 14 at net D 1.0,
    # 48 µm aperture, 6½ min; H-1-5222 p.2).
    populations: tuple[PopulationPrior, ...] = (
        PopulationPrior(radius_median=0.3409, radius_sigma=0.30, density0=1.0, q0=0.3, sigma_k0=0.35,
                        k_med0=9.3, q_fixed=0.3),
        PopulationPrior(radius_median=0.1705, radius_sigma=0.30, density0=18.0, q0=0.3, sigma_k0=1.9,
                        k_med0=35.0, q_fixed=0.3),
    )
    log_exposure_range: tuple[float, float] = (-3.0, 0.0)
    n_quad: int = 32  # Gauss-Hermite nodes during the fit (checked at 64 afterwards)
    data_file: str = "double_x_5222/characteristic_curves.csv"
    # "inset_fog": D_min(t) = shared base density + net fog(t) read from the datasheet's
    #   time-fog inset (axis units x 0.01, see that CSV's header). "free": one D_min per time.
    dmin_mode: str = "inset_fog"
    # "free": k_med and g fitted independently at each time; "power": smooth power laws in t
    time_model: str = "free"
    fog_file: str = "double_x_5222/inset_gamma_fog_vs_time.csv"
    fog_axis_scale: float = 0.01


@dataclass
class FitResult:
    stock: model.Stock
    config: FitConfig
    x: np.ndarray
    max_abs_error: dict = field(default_factory=dict)
    rms_error: dict = field(default_factory=dict)
    cost: float = 0.0
    nfev: int = 0


def load_curves(cfg: FitConfig):
    c = load_csv(cfg.data_file)
    curves = {}
    for t in cfg.times:
        m = (c["dev_time_min"] == t) & (c["log_exposure_lux_s"] >= cfg.log_exposure_range[0]) \
            & (c["log_exposure_lux_s"] <= cfg.log_exposure_range[1])
        curves[t] = (c["log_exposure_lux_s"][m], c["density"][m])
    return curves


# ----------------------------------------------------------------- parameter vector


def _specs(cfg: FitConfig, curves=None):
    """[(name, start, lower, upper)] for every fitted parameter, in vector order."""
    others = [t for t in cfg.times if t != cfg.reference_time]
    specs = []
    for p, pp in enumerate(cfg.populations):
        specs.append((f"ln_density[{p}]", np.log(pp.density0), np.log(1e-3), np.log(1e3)))
        if pp.q_fixed is None:
            specs.append((f"ln_q[{p}]", np.log(pp.q0), np.log(1e-4), np.log(1.0)))
        specs.append((f"ln_sigma_k[{p}]", np.log(pp.sigma_k0), np.log(0.02), np.log(6.0)))
    if cfg.time_model == "free":
        for t in cfg.times:
            specs += [(f"ln_k_med[{p},{t:g}]", np.log(pp.k_med0), np.log(0.5), np.log(1e5))
                      for p, pp in enumerate(cfg.populations)]
        # lower bound keeps g(t) >= 1 (developed silver at least as large as the crystal)
        specs += [(f"ln_g_ratio[{t:g}]", 0.0, np.log(1.0 / cfg.developed_radius_ratio_ref), np.log(3.0))
                  for t in others]
    elif cfg.time_model == "power":
        # k_med(t) = k_ref * (t / t_ref)^(-a_k);  g(t) = g_ref * (t / t_ref)^(b_g)
        specs += [(f"ln_k_med_ref[{p}]", np.log(pp.k_med0), np.log(0.5), np.log(1e5))
                  for p, pp in enumerate(cfg.populations)]
        specs += [("a_k", 1.0, -1.0, 6.0), ("b_g", 0.2, -0.5, 2.0)]
    else:
        raise ValueError(cfg.time_model)
    if cfg.dmin_mode == "free":
        specs += [(f"d_min[{t:g}]", float(np.min(curves[t][1])) - 0.01 if curves else 0.2, 0.0, 0.5)
                  for t in cfg.times]
    else:
        start = float(min(np.min(d) for _, d in curves.values())) - 0.02 if curves else 0.2
        specs += [("base_density", start, 0.0, 0.5)]
    return specs


def parameter_names(cfg: FitConfig) -> list[str]:
    return [s[0] for s in _specs(cfg)]


def inset_fog(cfg: FitConfig) -> dict[float, float]:
    """Net fog density at each fitted development time, from the datasheet inset."""
    f = load_csv(cfg.fog_file)
    ok = ~np.isnan(f["net_fog_axis_units"])
    t, v = f["dev_time_min"][ok], f["net_fog_axis_units"][ok] * cfg.fog_axis_scale
    return {tt: float(np.interp(tt, t, v)) for tt in cfg.times}


def initial_vector(cfg: FitConfig, curves) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    specs = _specs(cfg, curves)
    return tuple(np.array([s[i] for s in specs], float) for i in (1, 2, 3))


def unpack(x: np.ndarray, cfg: FitConfig) -> model.Stock:
    v = dict(zip(parameter_names(cfg), map(float, x)))
    P = len(cfg.populations)
    pops = tuple(
        model.GrainPopulation(np.exp(v[f"ln_density[{p}]"]), pp.radius_median, pp.radius_sigma,
                              pp.q_fixed if pp.q_fixed is not None else np.exp(v[f"ln_q[{p}]"]),
                              np.exp(v[f"ln_sigma_k[{p}]"]))
        for p, pp in enumerate(cfg.populations)
    )
    g_ref, t_ref = cfg.developed_radius_ratio_ref, cfg.reference_time
    kmed, g = {}, {}
    for t in cfg.times:
        if cfg.time_model == "free":
            kmed[t] = tuple(np.exp(v[f"ln_k_med[{p},{t:g}]"]) for p in range(P))
            g[t] = g_ref if t == t_ref else g_ref * np.exp(v[f"ln_g_ratio[{t:g}]"])
        else:
            kmed[t] = tuple(np.exp(v[f"ln_k_med_ref[{p}]"]) * (t / t_ref) ** (-v["a_k"]) for p in range(P))
            g[t] = g_ref * (t / t_ref) ** v["b_g"]
    if cfg.dmin_mode == "free":
        dmin = {t: v[f"d_min[{t:g}]"] for t in cfg.times}
    else:
        fog = inset_fog(cfg)
        dmin = {t: v["base_density"] + fog[t] for t in cfg.times}
    devs = tuple(model.Development(t, tuple(float(k) for k in kmed[t]), float(g[t]), float(dmin[t]))
                 for t in cfg.times)
    return model.Stock(pops, devs)


def residuals(x, cfg: FitConfig, curves, n_quad=None):
    stock = unpack(x, cfg)
    n = n_quad or cfg.n_quad
    return np.concatenate([model.density(le, stock, t, n) - d for t, (le, d) in curves.items()])


# ----------------------------------------------------------------- fitting


def fit(cfg: FitConfig | None = None, x0: np.ndarray | None = None, verbose: int = 0) -> FitResult:
    cfg = cfg or FitConfig()
    curves = load_curves(cfg)
    start, lo, hi = initial_vector(cfg, curves)
    if x0 is not None:
        start = np.clip(x0, lo + 1e-9, hi - 1e-9)
    sol = least_squares(residuals, start, bounds=(lo, hi), args=(cfg, curves), x_scale="jac",
                        method="trf", verbose=verbose, max_nfev=4000)
    return evaluate(sol.x, cfg, curves, cost=float(sol.cost), nfev=int(sol.nfev))


def evaluate(x, cfg: FitConfig, curves=None, n_quad: int = 64, cost: float = 0.0, nfev: int = 0) -> FitResult:
    curves = curves or load_curves(cfg)
    stock = unpack(x, cfg)
    res = FitResult(stock, cfg, np.asarray(x), cost=cost, nfev=nfev)
    for t, (le, d) in curves.items():
        err = model.density(le, stock, t, n_quad) - d
        res.max_abs_error[t] = float(np.max(np.abs(err)))
        res.rms_error[t] = float(np.sqrt(np.mean(err**2)))
    return res


# ----------------------------------------------------------------- persistence


def to_json(res: FitResult, path: Path, extra_notes: dict | None = None):
    names = parameter_names(res.config)
    doc = {
        "model": "filmsim.model (Boolean model of developed grains; see module docstring)",
        "fitted_to": res.config.data_file,
        "source": "KODAK Publication H-1-5222 (March 2022), Sensitometric Curves, p.3, via the digitized CSV",
        "fit_conditions": "D-96 at 21 C; daylight 1/50 s exposure; Status M (Blue) densitometry",
        "photons_per_um2_per_lux_s": res.stock.photons_per_um2_per_lux_s,
        "fixed": {
            "developed_radius_ratio_at_reference_time": res.config.developed_radius_ratio_ref,
            "reference_time_min": res.config.reference_time,
            "populations": [{"radius_median_um": p.radius_median, "radius_sigma": p.radius_sigma}
                            for p in res.config.populations],
        },
        "populations": [asdict(p) for p in res.stock.populations],
        "developments": [asdict(d) for d in res.stock.developments],
        "max_abs_density_error": {f"{t:g}": v for t, v in res.max_abs_error.items()},
        "rms_density_error": {f"{t:g}": v for t, v in res.rms_error.items()},
        "parameter_vector": dict(zip(names, map(float, res.x))),
    }
    if extra_notes:
        doc["notes"] = extra_notes
    Path(path).write_text(json.dumps(doc, indent=2) + "\n")


def from_json(path: Path) -> model.Stock:
    doc = json.loads(Path(path).read_text())
    pops = tuple(model.GrainPopulation(**p) for p in doc["populations"])
    devs = tuple(model.Development(**{**d, "threshold_median": tuple(d["threshold_median"])})
                 for d in doc["developments"])
    return model.Stock(pops, devs, doc["photons_per_um2_per_lux_s"])
