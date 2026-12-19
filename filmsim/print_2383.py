"""Printing on KODAK VISION Color Print Film 2383 (Step 14).

The negative is contact-printed: its spectral transmittance under the printer lamp
exposes the print's three layers, which form dyes; the print is projected with a xenon
lamp and the result is converted to the display.

**Print tone model (from the datasheet, no fit).** 2383's curves (H-1-2383 p.4) are
Status A densities of neutral sensitometric exposures, on one log E axis. Each layer's
dye amount is a function of its own exposure only, so at every log E the three Status A
densities are inverted, exactly, into the three dye amounts that give them:

    Status A( D-min(λ) + Σ c_k a_k(λ) ) = (D_B, D_G, D_R)(log E).

a_k are Kodak's dye curves (p.5). They are not peak-normalised: c = (1, 1, 1) plus
D-min is Kodak's visual neutral of density 1.0 under xenon light. Kodak's visual
neutral is a total density: it equals the three dyes plus about 0.07 (Status A B 0.097,
G 0.076, R 0.069, against the curves' D-min 0.11 / 0.05 / 0.05), so D-min(λ) = visual
neutral − Σ a_k (smoothed). Below where a curve starts on the graph it is held at its
first value. The layer exposures are in the sensitometer's log E, up to one constant per
layer, which the printer lights absorb.

**Printer.** Layer k's exposure is 10^t_k times the negative's printing transmittance

    τ_k = ∫ L(λ) T_neg(λ) S_k(λ) dλ / ∫ L(λ) S_k(λ) dλ   (−log10 τ_k: ISO printing density),

with L the printer lamp, S_k 2383's spectral sensitivity (p.5, at D = 1.0) and t_k the
printer light of layer k in log E (1 printer point = 0.025 log E). The lights are set so
the LAD patch prints neutral at visual density 1.0 (H-1-5219 p.2, H-1-2383 p.2).

**Neutral** means the colour of the print's D-min (the viewer's white). **Viewing.** The
print is lit by xenon light. Its colour is CIE XYZ of
L_xe(λ) 10^(−D_print(λ)), relative to the open beam (Y = 1). For the display, the print's
D-min is taken as white: XYZ is adapted from D-min under xenon to D65 (Bradford) and
scaled so D-min has Y = 1, then encoded as sRGB.

**Priors (not on the sheets):** printer lamp = 3200 K blackbody (tungsten halogen; the
2B UV filter and heat glass act outside 400–720 nm, where the negative's dye data stop);
xenon = 6500 K blackbody (Kodak's visual neutral is neutral within Δuv 0.001 for any
blackbody 3200–8000 K, so the data barely constrain it; 6500 K is the flat minimum);
no print grain or print MTF (2383 is far finer than the negative; Step 15 may add them).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import colour, datasheet, densitometry, spectral, units

STOCK_DIR = datasheet.DATA_DIR / "vision_2383"
WL = np.arange(400.0, 748.0 + 1e-9, 1.0)  # the dye graph's range from 400 nm
PRINT_WL = np.arange(400.0, 720.0 + 1e-9, 1.0)  # printing: where both the negative's dyes and 2383's sensitivity exist
DYES = ("yellow", "magenta", "cyan")  # formed by the B, G, R layers
SENS = ("yellow_forming", "magenta_forming", "cyan_forming")
PRINTER_POINT_LOG_E = 0.025
LAMP_K = 3200.0
XENON_K = 6500.0
LAD_VISUAL_DENSITY = 1.0


# --------------------------------------------------------------------------- data


@lru_cache(maxsize=None)
def _dye_table():
    d = datasheet.load_csv(STOCK_DIR / "spectral_dye_density.csv")
    return {n: (np.asarray(d["wavelength_nm"][d["curve"] == n], float), np.asarray(d["density"][d["curve"] == n], float))
            for n in (*DYES, "visual_neutral")}


def dye_curve(name: str, wavelength_nm=WL) -> np.ndarray:
    return np.interp(wavelength_nm, *_dye_table()[name])


def dye_spectra(wavelength_nm=WL) -> np.ndarray:
    """a_k(λ): the amounts of each dye in Kodak's visual neutral, (3, n), order Y, M, C."""
    return np.stack([dye_curve(n, wavelength_nm) for n in DYES])


def dmin_spectrum(wavelength_nm=WL, smooth_nm: float = 15.0) -> np.ndarray:
    """Visual neutral − Σ dyes (the neutral is a total density), smoothed with a moving mean."""
    wl = np.arange(WL[0], WL[-1] + 1e-9, 1.0)
    diff = dye_curve("visual_neutral", wl) - dye_spectra(wl).sum(axis=0)
    n = int(smooth_nm)
    pad = np.pad(diff, n // 2, mode="edge")
    sm = np.convolve(pad, np.ones(n) / n, mode="valid")[: wl.size]
    return np.interp(wavelength_nm, wl, sm)


@lru_cache(maxsize=None)
def _sens_table():
    d = datasheet.load_csv(STOCK_DIR / "spectral_sensitivity.csv")
    return {n: (np.asarray(d["wavelength_nm"][d["layer"] == n], float), np.asarray(d["log_sensitivity"][d["layer"] == n], float))
            for n in SENS}


def spectral_sensitivity(wavelength_nm=PRINT_WL) -> np.ndarray:
    """S_k(λ) (relative, 1/erg·cm⁻² at D = 1.0), zero outside the traced curves, (3, n)."""
    out = []
    for n in SENS:
        x, v = _sens_table()[n]
        out.append(np.where((wavelength_nm >= x[0]) & (wavelength_nm <= x[-1]), 10.0 ** np.interp(wavelength_nm, x, v), 0.0))
    return np.stack(out)


@lru_cache(maxsize=None)
def _curves():
    c = datasheet.load_csv(STOCK_DIR / "characteristic_curves.csv")
    return {k: (np.asarray(c["log_exposure_lux_s"][c["layer"] == k], float), np.asarray(c["density"][c["layer"] == k], float))
            for k in colour.LAYERS}


def status_a_of_dyes(c, wavelength_nm=WL) -> np.ndarray:
    """Status A B, G, R of D-min + Σ c_k a_k (c: (..., 3))."""
    c = np.asarray(c, float)
    D = dmin_spectrum(wavelength_nm) + c @ dye_spectra(wavelength_nm)
    return densitometry.status_a(D, wavelength_nm)


# --------------------------------------------------------------------------- tone model


@lru_cache(maxsize=None)
def tone_table(step: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """(log E grid, dye amounts (n, 3)): the exact inversion of the Status A curves."""
    cur = _curves()
    lo = min(v[0][0] for v in cur.values())
    hi = min(v[0][-1] for v in cur.values())
    x = np.arange(lo, hi + 1e-9, step)
    target = np.stack([np.interp(x, *cur[k]) for k in colour.LAYERS], axis=-1)  # flat below each start
    a = dye_spectra()
    p = densitometry.status_a_products(WL)
    dmin = dmin_spectrum()
    c = np.linalg.solve(_status_a_jacobian(np.ones(3)), (target - status_a_of_dyes(np.zeros(3))).T).T
    for _ in range(50):  # Newton on all points at once
        t = 10.0 ** -(dmin + c @ a)  # (n, wl)
        flux = t @ p.T  # (n, 3)
        d = -np.log10(flux / p.sum(axis=1))
        J = np.einsum("cl,nl,kl->nck", p, t, a) / flux[..., None]  # dD_c / dc_k
        step_c = np.linalg.solve(J, (target - d)[..., None])[..., 0]
        c = c + step_c
        if np.max(np.abs(step_c)) < 1e-12:
            break
    return x, c


def _status_a_jacobian(c) -> np.ndarray:
    p = densitometry.status_a_products(WL) * 10.0 ** -(dmin_spectrum() + np.asarray(c) @ dye_spectra())
    return (p / p.sum(axis=1, keepdims=True)) @ dye_spectra().T


def print_dye_amounts(log_exposure) -> np.ndarray:
    """Dye amounts (..., 3) for layer log exposures (..., 3) in sensitometer log E."""
    x, c = tone_table()
    le = np.asarray(log_exposure, float)
    return np.stack([np.interp(le[..., k], x, c[:, k]) for k in range(3)], axis=-1)


# --------------------------------------------------------------------------- printing


def lamp(wavelength_nm, temperature_k: float = LAMP_K) -> np.ndarray:
    return units.blackbody(wavelength_nm, temperature_k)


def printing_transmittance(neg_dye_amounts, wavelength_nm=PRINT_WL, lamp_k: float = LAMP_K,
                           film: str = "5219") -> np.ndarray:
    """τ_k for negative dye amounts (..., 3) above the D-min spectrum of the negative ``film``
    (a ``filmsim.stocks`` code); returns (..., 3)."""
    c = np.asarray(neg_dye_amounts, float)
    w = lamp(wavelength_nm, lamp_k) * spectral_sensitivity(wavelength_nm)  # (3, n)
    w = w / w.sum(axis=1, keepdims=True)
    t = 10.0 ** -colour.spectral_density(c, wavelength_nm, film)
    return t @ w.T


# --------------------------------------------------------------------------- viewing


def xenon(wavelength_nm=WL, temperature_k: float = XENON_K) -> np.ndarray:
    return units.blackbody(wavelength_nm, temperature_k)


def print_xyz(print_dye_amounts, wavelength_nm=WL, xenon_k: float = XENON_K) -> np.ndarray:
    """CIE XYZ of the projected print, relative to the open xenon beam (Y = 1), (..., 3)."""
    c = np.asarray(print_dye_amounts, float)
    L = xenon(wavelength_nm, xenon_k)
    cmf = spectral.cmf_xyz(wavelength_nm)  # (3, n)
    w = cmf * L
    t = 10.0 ** -(dmin_spectrum(wavelength_nm) + c @ dye_spectra(wavelength_nm))
    return (t @ w.T) / w[1].sum()


def visual_density(print_dye_amounts) -> np.ndarray:
    return -np.log10(print_xyz(print_dye_amounts)[..., 1])


def xenon_white_xyz() -> np.ndarray:
    L = xenon(WL)
    w = spectral.cmf_xyz(WL) * L
    return w.sum(axis=1) / w[1].sum()


def lab(xyz, white) -> np.ndarray:
    from .upsample import xyz_to_lab

    return xyz_to_lab(np.asarray(xyz, float), np.asarray(white, float))


# --------------------------------------------------------------------------- the printer


@dataclass(frozen=True)
class Printer:
    """Printer lights t_k (log10 exposure factors) for the B, G, R print layers, printing
    the negative ``film`` (a ``filmsim.stocks`` code: whose dyes the lamp shines through)."""

    lights_log_e: tuple[float, float, float]
    notes: dict = field(default_factory=dict, compare=False, hash=False)
    film: str = "5219"

    def trimmed(self, points=(0.0, 0.0, 0.0)) -> "Printer":
        """Printer lights changed by ``points`` (+ = more exposure = darker print)."""
        return Printer(tuple(t + p * PRINTER_POINT_LOG_E for t, p in zip(self.lights_log_e, np.broadcast_to(points, 3))),
                       self.notes, self.film)

    def print_log_exposure(self, neg_dye_amounts) -> np.ndarray:
        return (np.log10(printing_transmittance(neg_dye_amounts, film=self.film))
                + np.asarray(self.lights_log_e))

    def print_dye_amounts(self, neg_dye_amounts) -> np.ndarray:
        return print_dye_amounts(self.print_log_exposure(neg_dye_amounts))


def lad_printer(lad_neg_dye_amounts, visual_density_aim: float = LAD_VISUAL_DENSITY,
                film: str = "5219") -> Printer:
    """Printer lights that print the LAD patch neutral at visual density ``visual_density_aim``.

    Neutral means CIELAB a* = b* = 0 against the print's own D-min under xenon: the viewer
    adapts to the screen's white, which is the print's D-min (slightly yellow against the
    open beam: Status A B 0.097 vs G 0.076, R 0.069).
    """
    from scipy.optimize import least_squares

    white = print_white_xyz()
    tau = np.log10(printing_transmittance(lad_neg_dye_amounts, film=film))

    def resid(t):
        c = print_dye_amounts(tau + t)
        xyz = print_xyz(c)
        L = lab(xyz, white)
        return [L[1] / 10.0, L[2] / 10.0, -np.log10(xyz[1]) - visual_density_aim]

    x, c = tone_table()
    t0 = np.array([np.interp(1.0, c[:, k], x) for k in range(3)]) - tau  # start where each dye amount is 1
    sol = least_squares(resid, t0, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return Printer(tuple(map(float, sol.x)), notes=dict(lad_neg_dye_amounts=list(map(float, lad_neg_dye_amounts)),
                                                         visual_density_aim=visual_density_aim,
                                                         residual=list(map(float, sol.fun))), film=film)


# --------------------------------------------------------------------------- display

BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
D65_XYZ = np.array([0.95047, 1.0, 1.08883])
XYZ_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560],
                        [0.0556434, -0.2040259, 1.0572252]])


def display_matrix(white_xyz) -> np.ndarray:
    """XYZ to linear sRGB, adapting white_xyz to D65 (Bradford). The adaptation maps the white
    onto D65 itself (Y = 1), so it also sets the brightness."""
    w = np.asarray(white_xyz, float)
    src, dst = BRADFORD @ w, BRADFORD @ D65_XYZ
    cat = np.linalg.inv(BRADFORD) @ np.diag(dst / src) @ BRADFORD
    return XYZ_TO_SRGB @ cat


def srgb_encode(lin) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def print_white_xyz() -> np.ndarray:
    """The print's D-min under xenon: the display white."""
    return print_xyz(print_dye_amounts(np.full(3, -9.0)))


# --------------------------------------------------------------------------- per-pixel lookup tables

NEG_RANGE = (-0.7, 2.9)  # negative dye amounts per pixel (fog-grain-free pixels go below 0)
PRINT_RANGE = (-0.1, 4.5)  # print dye amounts (D-max plateau ~4.1–4.3)
LUT_N = 49


@lru_cache(maxsize=4)
def _neg_lut(n: int = LUT_N, lamp_k: float = LAMP_K, film: str = "5219") -> np.ndarray:
    """log10 τ_k on an n³ grid of the negative's dye amounts, (n, n, n, 3)."""
    g = np.linspace(*NEG_RANGE, n)
    c = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    wl = PRINT_WL
    return np.log10(printing_transmittance(c, wl, lamp_k, film)).reshape(n, n, n, 3)


@lru_cache(maxsize=4)
def _print_lut(n: int = LUT_N, xenon_k: float = XENON_K) -> np.ndarray:
    """log10 XYZ of the projected print on an n³ grid of print dye amounts, (n, n, n, 3)."""
    g = np.linspace(*PRINT_RANGE, n)
    c = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    wl = WL
    return np.log10(print_xyz(c, wl, xenon_k)).reshape(n, n, n, 3)


def _interp3(lut: np.ndarray, rng, x: np.ndarray) -> np.ndarray:
    """Trilinear interpolation of an (n, n, n, K) table over [rng]³ at points (..., 3)."""
    from scipy.ndimage import map_coordinates

    n = lut.shape[0]
    pts = np.asarray(x, np.float64).reshape(-1, 3)
    coords = ((np.clip(pts, *rng) - rng[0]) / (rng[1] - rng[0]) * (n - 1)).T
    out = np.stack([map_coordinates(lut[..., k], coords, order=1, mode="nearest") for k in range(lut.shape[-1])], -1)
    return out.reshape(*np.shape(x)[:-1], lut.shape[-1])


# --------------------------------------------------------------------------- viewing conditions


@dataclass(frozen=True)
class Viewing:
    """How the projected print is seen, carried over to the display.

    flare:          veiling light on the screen as a fraction of the white (lens flare and
                    room reflections), in the projector's colour; the print's own black
                    then sits at about ``flare`` of white instead of 10^-D-max.
    surround_gamma: exponent on luminance (relative to white) that carries the image from a
                    dark theatre to the display's surround, at constant chromaticity. In a
                    dark surround the same image looks lower in contrast, so a display in a
                    lit room needs less contrast for the same appearance (< 1).
    """

    flare: float = 0.0
    surround_gamma: float = 1.0
    name: str = "custom"

    def apply(self, xyz: np.ndarray, white_xyz) -> np.ndarray:
        w = np.asarray(white_xyz, float)
        x = xyz / w[1]
        if self.flare:
            x = (x + self.flare * w / w[1]) / (1.0 + self.flare)
        if self.surround_gamma != 1.0:
            y = np.maximum(x[..., 1:2], 1e-12)
            x = x * y ** (self.surround_gamma - 1.0)
        return x * w[1]


# Surround (a prior, not on the sheets): CIECAM02 (CIE 159:2004) surround exponents
# c = 0.525 (dark) and 0.59 (dim); equal lightness J ∝ A^(c·z) gives A_dim = A_dark^(0.525 / 0.59)
# = A^0.89, carried to luminance. The screen view has no flare by default, so blacks stay black
# (a choice; real theatre projection adds roughly 0.5% of white, e.g. ``Viewing(0.005, ...)``).
THEATRE = Viewing(0.0, 1.0, "theatre")  # the print as projected, no flare (Step 14 checkpoint)
SCREEN = Viewing(0.0, 0.525 / 0.59, "screen")  # a projected print, seen on a display in a dim room
PROJECTION_FLARE = 0.005  # typical theatre flare, for --flare


def print_image(neg_dye_amounts: np.ndarray, printer: Printer, rows_per_chunk: int = 256,
                viewing: Viewing = THEATRE) -> np.ndarray:
    """Linear display RGB (sRGB primaries, D65; the print's D-min = 1) for negative dye
    amounts per pixel (h, w, 3), through the printer, xenon projection and ``viewing``."""
    neg, prn = _neg_lut(film=printer.film), _print_lut()
    white = print_white_xyz()
    m = display_matrix(white)
    t = np.asarray(printer.lights_log_e)
    xt, ct = tone_table()
    out = np.empty(neg_dye_amounts.shape, np.float32)
    for r in range(0, out.shape[0], rows_per_chunk):
        c = neg_dye_amounts[r:r + rows_per_chunk]
        le = _interp3(neg, NEG_RANGE, c) + t
        cp = np.stack([np.interp(le[..., k], xt, ct[:, k]) for k in range(3)], axis=-1)
        xyz = 10.0 ** _interp3(prn, PRINT_RANGE, cp)
        if viewing is not THEATRE:
            xyz = viewing.apply(xyz, white)
        out[r:r + rows_per_chunk] = xyz @ m.T
    return out
