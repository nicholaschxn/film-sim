"""Colour-negative tone model: three grain layers forming dyes (Step 11, VISION3 500T 5219).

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

Exposure H_k is in 3200 K-equivalent lux-s (``filmsim.layers``): the characteristic
curves were exposed with 3200 K tungsten, so a neutral exposure has H_B = H_G = H_R.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import datasheet, densitometry, model

STOCK_DIR = datasheet.DATA_DIR / "vision3_5219"
LAYERS = ("B", "G", "R")  # blue-, green-, red-sensitive
DYES = ("yellow", "magenta", "cyan")  # the dye each layer forms
WL = np.arange(400.0, 800.0 + 0.5, 1.0)  # the dye graph's range
PROCESS = "ECN-2"
PROCESS_TIME_MIN = 3.25  # ECN-2 colour developer, 3 min 15 s (Kodak H-24.07)


@lru_cache(maxsize=None)
def _dye_table():
    d = datasheet.load_csv(STOCK_DIR / "spectral_dye_density.csv")
    out = {}
    for name in DYES + ("midscale_neutral", "minimum"):
        m = d["curve"] == name
        out[name] = (np.asarray(d["wavelength_nm"][m], float), np.asarray(d["density"][m], float))
    return out


def dye_curve(name: str, wavelength_nm=WL) -> np.ndarray:
    """A curve of the datasheet's dye graph, held at its end values outside the traced range."""
    return np.interp(wavelength_nm, *_dye_table()[name])


def dye_spectra(wavelength_nm=WL) -> np.ndarray:
    """a_k(λ): peak-normalized yellow, magenta, cyan densities, shape (3, n)."""
    return np.stack([dye_curve(n, wavelength_nm) for n in DYES])


def dmin_spectrum(wavelength_nm=WL) -> np.ndarray:
    return dye_curve("minimum", wavelength_nm)


@dataclass(frozen=True)
class ColourStock:
    """Three layers (B, G, R), each a one-development ``model.Stock``.

    Each layer's ``base_fog_density`` is its fog dye amount, and its ``density`` is its dye
    amount at the dye's peak.
    """

    layers: tuple[model.Stock, model.Stock, model.Stock]
    time_min: float = PROCESS_TIME_MIN
    notes: dict = field(default_factory=dict, compare=False, hash=False)

    def dye_amounts(self, log_exposure, n_quad: int = 48) -> np.ndarray:
        """c_k for log10 layer exposures (..., 3) (3200 K-equivalent lux-s); returns (..., 3)."""
        le = np.asarray(log_exposure, float)
        return np.stack([np.reshape(model.density(le[..., k], s, self.time_min, n_quad), le.shape[:-1])
                         for k, s in enumerate(self.layers)], axis=-1)

    def max_dye_amounts(self) -> np.ndarray:
        """Dye amounts when every crystal has developed (each layer's Boolean ceiling)."""
        return np.array([model.max_density(s, self.time_min) for s in self.layers])


def spectral_density(dye_amounts, wavelength_nm=WL) -> np.ndarray:
    """D(λ) = D_min(λ) + Σ c_k a_k(λ) for dye amounts (..., 3); returns (..., n)."""
    return dmin_spectrum(wavelength_nm) + np.asarray(dye_amounts, float) @ dye_spectra(wavelength_nm)


def status_m_from_amounts(dye_amounts, wavelength_nm=WL) -> np.ndarray:
    """Status M B, G, R densities of the film with these dye amounts."""
    return densitometry.status_m(spectral_density(dye_amounts, wavelength_nm), wavelength_nm)


def status_m_density(log_exposure, stock: ColourStock, n_quad: int = 48) -> np.ndarray:
    """Status M B, G, R densities for log10 layer exposures (..., 3)."""
    return status_m_from_amounts(stock.dye_amounts(log_exposure, n_quad))


def neutral_status_m(log_exposure, stock: ColourStock, n_quad: int = 48) -> np.ndarray:
    """Status M B, G, R densities for a neutral 3200 K exposure (all layers at log_exposure)."""
    le = np.asarray(log_exposure, float)
    return status_m_density(np.repeat(le[..., None], 3, axis=-1), stock, n_quad)


def midscale_check(stock: ColourStock, band=(410.0, 780.0)) -> dict:
    """Compare the model's neutral with the datasheet's midscale neutral spectrum.

    The datasheet does not give the midscale exposure. It is set where the model's Status M
    green density equals that of the datasheet's midscale curve (which includes D-min).
    The spectral error is then measured over ``band``, inside every traced curve's range.
    """
    from scipy.optimize import brentq

    target = densitometry.status_m(dye_curve("midscale_neutral"), WL)
    le = brentq(lambda x: float(neutral_status_m(x, stock)[1]) - target[1], -4.0, 1.0, xtol=1e-6)
    amounts = stock.dye_amounts(np.full(3, le))
    model_spec = spectral_density(amounts)
    sel = (WL >= band[0]) & (WL <= band[1])
    err = (model_spec - dye_curve("midscale_neutral"))[sel]
    # the best any mix of the three dyes can do (D-min fixed): the floor for this check
    a = dye_spectra().T[sel]
    best = np.linalg.lstsq(a, (dye_curve("midscale_neutral") - dmin_spectrum())[sel], rcond=None)[0]
    floor = a @ best + dmin_spectrum()[sel] - dye_curve("midscale_neutral")[sel]
    return dict(log_exposure=float(le), dye_amounts=amounts.tolist(), best_dye_amounts=best.tolist(),
                status_m_model=neutral_status_m(le, stock).tolist(), status_m_datasheet=target.tolist(),
                rms_error=float(np.sqrt(np.mean(err**2))), max_abs_error=float(np.max(np.abs(err))),
                rms_floor=float(np.sqrt(np.mean(floor**2))), band_nm=list(band))
