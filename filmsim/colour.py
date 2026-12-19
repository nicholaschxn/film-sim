"""Colour-negative tone model: three grain layers forming dyes (Step 11; VISION3 5219, 5207).

Each emulsion layer k (blue-, green-, red-sensitive) is the Boolean grain model of
``filmsim.model``: Poisson crystals in two log-normal populations, Poisson photon
absorption, log-normal per-grain thresholds. A developed grain forms a dye cloud instead
of opaque silver. The model's density for layer k is read as that layer's **dye
amount** c_k: the density its dye adds at the dye's peak wavelength (Kodak's single-dye
curves are peak-normalized). Fog is a small dye amount per layer, carried in the
``base_fog_density`` slot of each layer's ``model.Development``.

Spectral density of the processed film:

    D(λ) = D_min(λ) + Σ_k c_k(H_k) · a_k(λ),

where a_k are the datasheet's yellow, magenta and cyan dye densities (peak 1, net of
D-min, including unwanted absorptions and the mask change as coloured coupler is used
up) and D_min(λ) is the datasheet's minimum density (base + coloured-coupler mask).
Dye densities add (Beer–Lambert). That holds at the macro scale whenever dye clouds
are thin enough that a cloud's transmittance is close to linear in its density. Step 12
revisits this with the cloud density that granularity requires.

The R/G/B densities are not assumed: they are ISO Status M densities of D(λ)
(``filmsim.densitometry``), as Kodak measured them.

Exposure H_k is in reference-equivalent lux-s (``filmsim.layers``): the characteristic
curves were exposed with the stock's reference light (5219: 3200 K tungsten; 5207: 5500 K
daylight), so a neutral exposure under that light has H_B = H_G = H_R.

The dye spectra belong to the stock: every spectral function takes ``film`` (a product code
from ``filmsim.stocks``, default 5219), and a ``ColourStock`` carries its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import datasheet, densitometry, model, stocks

LN10 = np.log(10.0)

STOCK_DIR = stocks.get("5219").data_dir  # the default film's data (see stocks.get(film).data_dir)
LAYERS = ("B", "G", "R")  # blue-, green-, red-sensitive
DYES = ("yellow", "magenta", "cyan")  # the dye each layer forms
WL = np.arange(400.0, 800.0 + 0.5, 1.0)  # the dye graph's range
PROCESS = "ECN-2"
PROCESS_TIME_MIN = 3.25  # ECN-2 colour developer, 3 min 15 s (Kodak H-24.07)


@lru_cache(maxsize=None)
def _dye_table(film: str = stocks.DEFAULT):
    d = datasheet.load_csv(stocks.get(film).data_dir / "spectral_dye_density.csv")
    out = {}
    for name in DYES + ("midscale_neutral", "minimum"):
        m = d["curve"] == name
        out[name] = (np.asarray(d["wavelength_nm"][m], float), np.asarray(d["density"][m], float))
    return out


def dye_curve(name: str, wavelength_nm=WL, film: str = stocks.DEFAULT) -> np.ndarray:
    """A curve of the datasheet's dye graph, held at its end values outside the traced range."""
    return np.interp(wavelength_nm, *_dye_table(film)[name])


def dye_spectra(wavelength_nm=WL, film: str = stocks.DEFAULT) -> np.ndarray:
    """a_k(λ): peak-normalized yellow, magenta, cyan densities, shape (3, n)."""
    return np.stack([dye_curve(n, wavelength_nm, film) for n in DYES])


def dmin_spectrum(wavelength_nm=WL, film: str = stocks.DEFAULT) -> np.ndarray:
    return dye_curve("minimum", wavelength_nm, film)


@dataclass(frozen=True)
class ColourStock:
    """Three layers (B, G, R), each a one-development ``model.Stock``.

    Each layer's ``base_fog_density`` is its fog dye amount, and its ``density`` is its dye
    amount at the dye's peak.
    """

    layers: tuple[model.Stock, model.Stock, model.Stock]
    time_min: float = PROCESS_TIME_MIN
    film: str = stocks.DEFAULT  # product code: whose dye spectra and D-min (filmsim.stocks)
    notes: dict = field(default_factory=dict, compare=False, hash=False)

    def layer_amounts(self, log_exposure, n_quad: int = 48) -> np.ndarray:
        """Each layer's total dye amount (``model.density``, fog included) for log10 layer
        exposures (..., 3) in reference-equivalent lux-s; returns (..., 3)."""
        le = np.asarray(log_exposure, float)
        return np.stack([np.reshape(model.density(le[..., k], s, self.time_min, n_quad), le.shape[:-1])
                         for k, s in enumerate(self.layers)], axis=-1)

    def fog_grain_amounts(self, n_quad: int = 48) -> np.ndarray:
        """Dye amounts of the fog grains alone (unexposed film). Kodak's D-min spectrum already
        contains their dye, so ``dye_amounts`` subtracts them."""
        return np.array([float(np.reshape(model.net_density(np.array(-20.0), s, self.time_min, n_quad), -1)[0])
                         for s in self.layers])

    def dye_amounts(self, log_exposure, n_quad: int = 48) -> np.ndarray:
        """c_k: dye amounts on top of the datasheet's D-min spectrum, for log10 layer exposures
        (..., 3) in reference-equivalent lux-s; returns (..., 3)."""
        return self.layer_amounts(log_exposure, n_quad) - self.fog_grain_amounts(n_quad)

    def max_dye_amounts(self) -> np.ndarray:
        """Dye amounts when every crystal has developed (each layer's ceiling)."""
        return np.array([model.max_density(s, self.time_min) for s in self.layers]) - self.fog_grain_amounts()


def spectral_density(dye_amounts, wavelength_nm=WL, film: str = stocks.DEFAULT) -> np.ndarray:
    """D(λ) = D_min(λ) + Σ c_k a_k(λ) for dye amounts (..., 3); returns (..., n)."""
    return dmin_spectrum(wavelength_nm, film) + np.asarray(dye_amounts, float) @ dye_spectra(wavelength_nm, film)


def status_m_from_amounts(dye_amounts, wavelength_nm=WL, film: str = stocks.DEFAULT) -> np.ndarray:
    """Status M B, G, R densities of the film with these dye amounts."""
    return densitometry.status_m(spectral_density(dye_amounts, wavelength_nm, film), wavelength_nm)


def status_m_jacobian(dye_amounts, wavelength_nm=WL, film: str = stocks.DEFAULT) -> np.ndarray:
    """d(Status M B, G, R) / d(c_B, c_G, c_R) at the given dye amounts, shape (3 channels, 3 layers)."""
    p = densitometry.status_m_products(wavelength_nm) * 10.0 ** -spectral_density(dye_amounts, wavelength_nm, film)
    return (p / p.sum(axis=1, keepdims=True)) @ dye_spectra(wavelength_nm, film).T


def layer_granularity(log_exposure, stock: ColourStock, aperture_diameter_um: float = 48.0,
                      n_quad: int = 24, n_d: int = 801) -> np.ndarray:
    """RMS fluctuation of each layer's dye amount through a circular aperture, shape (3,)."""
    return np.array([model.rms_granularity_at(float(le), s, stock.time_min, aperture_diameter_um, n_quad, n_d)
                     for le, s in zip(np.broadcast_to(log_exposure, (3,)), stock.layers)])


def channel_granularity_linear(log_exposure, stock: ColourStock, aperture_diameter_um: float = 48.0,
                               n_quad: int = 24, n_d: int = 801) -> np.ndarray:
    """Linearised Status M granularity: σ_ch² = Σ_k J_ch,k² σ_k², with J the Status M
    Jacobian and σ_k each layer's fluctuation. Exact only for thin dye; it overstates
    dense coverage sublayers (see ``channel_granularity``). Fast: a fitting stage."""
    le = float(log_exposure)
    j = status_m_jacobian(stock.dye_amounts(np.full(3, le)), film=stock.film)
    return np.sqrt((j**2) @ (layer_granularity(le, stock, aperture_diameter_um, n_quad, n_d) ** 2))


def channel_granularity(log_exposure, stock: ColourStock, aperture_diameter_um: float = 48.0,
                        n_quad: int = 24, n_d: int = 201, step_nm: float = 5.0) -> np.ndarray:
    """Status M B, G, R RMS granularity σ_D of a neutral exposure (Kodak's quantity / 1000).

    Exact for coverage sublayers, at the level of points: a densitometer averages the
    spectral transmittance over its aperture, and at a point each sublayer is either
    covered (its dye at density D_p a_k(λ)) or not. With w(λ) the Status M weights and
    C(λ) the transmittance of D-min and fog dye,

        T_ch(x) = Σ_λ w C Π_kp f_kp(λ)^b_kp(x),   f = 10^(−D_p a_k(λ)),  b ∈ {0, 1},

    and as sublayers are independent, E[T_ch(x) T_ch(x + d)] = Σ_λλ' w w' C C' Π_kp
    (P00 + P01 (f + f') + P11 f f'), with P00 = e^(−2m + μ(d)) (both points uncovered),
    P01 = e^−m − P00 and P11 = 1 − 2e^−m + P00 (``model.coverage_terms``). The covariance is
    integrated over the aperture's set covariance and σ_D = σ_T / (T ln 10).

    Linearising instead (σ_ch² = Σ_k J² σ_k², J the Status M Jacobian) overstates the
    granularity by up to ~12% at high density, because the dye at a covered point is far
    from a small perturbation. A render with point-sized pixels agrees with this exact
    form (Step 12). ``n_d`` points per sublayer sample its covariance range; ``step_nm``
    is the wavelength step (5 nm: within 0.3% of 1 nm).
    """
    le = float(log_exposure)
    wl = np.arange(WL[0], WL[-1] + 1e-9, step_nm)
    prod = densitometry.status_m_products(wl)
    prod = prod / prod.sum(axis=1, keepdims=True)
    a = dye_spectra(wl, stock.film)
    fog = np.array([s.development(stock.time_min).base_fog_density for s in stock.layers])
    base = 10.0 ** -(dmin_spectrum(wl, stock.film) + (fog - stock.fog_grain_amounts()) @ a)
    # one distance grid for all sublayers: each contributes n_d points over its own range
    reach = [2 * s.development(stock.time_min).developed_radius_ratio * p.radius_median * np.exp(6.0 * p.radius_sigma)
             for s in stock.layers for p in s.populations]
    d = np.unique(np.concatenate([np.linspace(0.0, r, n_d) for r in reach]))
    terms = [(k, stock.layers[k].development(stock.time_min).coverage_density[p], m, mu)
             for k in range(3)
             for p, (m, mu) in enumerate(model.coverage_terms(d, le, stock.layers[k], stock.time_min, n_quad))]
    ar = 0.5 * aperture_diameter_um
    g_ap = model.disc_overlap_area(d, ar) * 2 * np.pi * d / (np.pi * ar * ar) ** 2
    out = np.empty(3)
    for c in range(3):
        sel = prod[c] > 1e-4 * prod[c].max()
        v = prod[c, sel] * base[sel]
        mean = np.ones(sel.sum())
        second = np.ones((d.size, sel.sum(), sel.sum()))
        for k, dens, m, mu in terms:
            f = 10.0 ** (-dens * a[k, sel])
            e = np.exp(-m)
            mean *= e + (1.0 - e) * f
            p00 = np.exp(mu - 2.0 * m)[:, None, None]
            second *= p00 + (e - p00) * (f[:, None] + f[None, :]) + (1.0 - 2.0 * e + p00) * np.outer(f, f)
        T = v @ mean
        cov = np.einsum("i,j,dij->d", v, v, second) - T * T
        out[c] = np.sqrt(max(np.trapezoid(cov * g_ap, d), 0.0)) / (T * LN10)
    return out


def status_m_density(log_exposure, stock: ColourStock, n_quad: int = 48) -> np.ndarray:
    """Status M B, G, R densities for log10 layer exposures (..., 3)."""
    return status_m_from_amounts(stock.dye_amounts(log_exposure, n_quad), film=stock.film)


def neutral_status_m(log_exposure, stock: ColourStock, n_quad: int = 48) -> np.ndarray:
    """Status M B, G, R densities for a neutral exposure under the stock's reference light
    (all layers at log_exposure)."""
    le = np.asarray(log_exposure, float)
    return status_m_density(np.repeat(le[..., None], 3, axis=-1), stock, n_quad)


def midscale_check(stock: ColourStock, band=(410.0, 780.0)) -> dict:
    """Compare the model's neutral with the datasheet's midscale neutral spectrum.

    The datasheet does not give the midscale exposure. It is set where the model's Status M
    green density equals that of the datasheet's midscale curve (which includes D-min).
    The spectral error is then measured over ``band``, inside every traced curve's range.
    """
    from scipy.optimize import brentq

    f = stock.film
    neutral = dye_curve("midscale_neutral", WL, f)
    target = densitometry.status_m(neutral, WL)
    le = brentq(lambda x: float(neutral_status_m(x, stock)[1]) - target[1], -4.0, 1.0, xtol=1e-6)
    amounts = stock.dye_amounts(np.full(3, le))
    model_spec = spectral_density(amounts, WL, f)
    sel = (WL >= band[0]) & (WL <= band[1])
    err = (model_spec - neutral)[sel]
    # the best any mix of the three dyes can do (D-min fixed): the floor for this check
    a = dye_spectra(WL, f).T[sel]
    best = np.linalg.lstsq(a, (neutral - dmin_spectrum(WL, f))[sel], rcond=None)[0]
    floor = a @ best + dmin_spectrum(WL, f)[sel] - neutral[sel]
    return dict(log_exposure=float(le), dye_amounts=amounts.tolist(), best_dye_amounts=best.tolist(),
                status_m_model=neutral_status_m(le, stock).tolist(), status_m_datasheet=target.tolist(),
                rms_error=float(np.sqrt(np.mean(err**2))), max_abs_error=float(np.max(np.abs(err))),
                rms_floor=float(np.sqrt(np.mean(floor**2))), band_nm=list(band))
