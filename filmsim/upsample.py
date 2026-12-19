"""Spectral upsampling of colours: Jakob & Hanika (2019) sigmoid-polynomial reflectances.

A camera records three numbers per pixel; film responds to the spectrum. Following
W. Jakob and J. Hanika, "A Low-Dimensional Function Space for Efficient Spectral
Upsampling", Computer Graphics Forum 38(2), 2019, each colour is explained as a smooth
reflectance

    r(λ) = S(c0·t² + c1·t + c2),   S(x) = ½ + x / (2·sqrt(1 + x²)),   t = (λ − 360) / 470,

lit by the scene illuminant I(λ). The three coefficients are chosen so that the colour
of r·I matches the target colour (CIELAB distance, relative to the illuminant's white).
r stays inside [0, 1], so it is a physically plausible reflectance, and among such
spectra it is smooth.

Scene-referred pixels have no upper bound, so colours are handled the way PBRT-v4's
RGBIlluminantSpectrum does: in illuminant-relative linear RGB (the illuminant maps to
(1, 1, 1)), a colour with largest channel m is m·2 times the reflectance whose RGB is
rgb / (2m), i.e. whose largest channel is ½. Those colours lie on three faces of the
cube (one per largest channel), each a 2D grid over the other two channels in [0, ½].
The coefficients are fitted at the grid nodes once per illuminant. Any spectral
integral ∫ r(λ) I(λ) w(λ) dλ (layer exposures, XYZ) is then tabulated at the nodes and
interpolated bilinearly per pixel. XYZ is linear in RGB, so its interpolation is exact
wherever the nodes are fitted exactly.

The RGB primaries are Rec. ITU-R BT.2020's, which cover more real surface colours than
sRGB. Colours outside the cube (a negative channel) are clipped to its surface.
Colours that no reflectance can produce (near the spectral locus) get the closest fit;
``Upsampler.residual_de`` records the CIELAB error at every node.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import spectral, units

WL_MIN, WL_MAX = 360.0, 830.0
WAVELENGTHS = np.arange(WL_MIN, WL_MAX + 0.5, 5.0)
GRID_N = 64

# Rec. ITU-R BT.2020 primaries and D65 white (chromaticities x, y)
REC2020_XY = np.array([[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]])
D65_XY = np.array([0.3127, 0.3290])


def _xy_to_xyz(xy):
    xy = np.asarray(xy, float)
    return np.array([xy[0] / xy[1], 1.0, (1 - xy[0] - xy[1]) / xy[1]])


def rgb_to_xyz_matrix(primaries_xy=REC2020_XY, white_xy=D65_XY) -> np.ndarray:
    """Linear RGB → XYZ for the given primaries, white (1, 1, 1) → white with Y = 1."""
    p = np.stack([_xy_to_xyz(c) for c in primaries_xy], axis=1)
    return p * np.linalg.solve(p, _xy_to_xyz(white_xy))


def sigmoid(x):
    return 0.5 + x / (2.0 * np.sqrt(1.0 + x * x))


def _t(wl):
    return (np.asarray(wl, float) - WL_MIN) / (WL_MAX - WL_MIN)


def reflectance(coeffs, wl=WAVELENGTHS) -> np.ndarray:
    """r(λ) for coefficient vectors coeffs (..., 3); returns (..., n_wl)."""
    c = np.asarray(coeffs, float)
    t = _t(wl)
    x = c[..., 0:1] * t * t + c[..., 1:2] * t + c[..., 2:3]
    return sigmoid(x)


# --------------------------------------------------------------------------- CIELAB

_DELTA = 6.0 / 29.0


def _f(u):
    return np.where(u > _DELTA**3, np.cbrt(np.maximum(u, 1e-30)), u / (3 * _DELTA**2) + 4.0 / 29.0)


def _df(u):
    return np.where(u > _DELTA**3, 1.0 / (3.0 * np.cbrt(np.maximum(u, 1e-30)) ** 2), 1.0 / (3 * _DELTA**2))


def xyz_to_lab(xyz, white) -> np.ndarray:
    f = _f(np.asarray(xyz, float) / white)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def _lab_jacobian(xyz, white):
    """d Lab / d XYZ, shape (..., 3, 3)."""
    d = _df(np.asarray(xyz, float) / white) / white
    j = np.zeros(xyz.shape[:-1] + (3, 3))
    j[..., 0, 1] = 116 * d[..., 1]
    j[..., 1, 0] = 500 * d[..., 0]
    j[..., 1, 1] = -500 * d[..., 1]
    j[..., 2, 1] = 200 * d[..., 1]
    j[..., 2, 2] = -200 * d[..., 2]
    return j


# --------------------------------------------------------------------------- fitting


def _colour_weights(illuminant, wl):
    """Per-wavelength XYZ weights of r: XYZ(r) = r @ W, with Y(r = 1) = 1."""
    dwl = np.gradient(wl)
    w = (spectral.cmf_xyz(wl) * illuminant * dwl).T  # (n_wl, 3)
    return w / w[:, 1].sum()


def fit_coefficients(xyz_target, illuminant, wl=WAVELENGTHS, init=None, iters=60, steps=12):
    """Fit sigmoid-polynomial coefficients so that XYZ(r · I) = xyz_target (relative to I's white).

    Vectorized Levenberg–Marquardt in CIELAB, with continuation from mid grey (target
    blended in over ``steps`` stages) unless ``init`` is given. Returns (coeffs, ΔE).
    """
    xyz_target = np.asarray(xyz_target, float)
    shape = xyz_target.shape[:-1]
    tgt = xyz_target.reshape(-1, 3)
    w = _colour_weights(illuminant, wl)
    white = w.sum(axis=0)
    t = _t(wl)
    basis = np.stack([t * t, t, np.ones_like(t)])  # (3, n_wl)
    c = np.zeros((len(tgt), 3)) if init is None else np.asarray(init, float).reshape(-1, 3).copy()
    grey = 0.5 * white
    mu = np.full(len(tgt), 1e-3)

    def residual(cc, lab_t):
        x = cc @ basis
        xyz = sigmoid(x) @ w
        return xyz, xyz_to_lab(xyz, white) - lab_t, x

    stages = [1.0] if init is not None else np.linspace(1.0 / steps, 1.0, steps)
    for k, a in enumerate(stages):
        lab_t = xyz_to_lab(grey + a * (tgt - grey), white)
        n_it = iters if k == len(stages) - 1 else 8
        xyz, r, x = residual(c, lab_t)
        err = np.einsum("ij,ij->i", r, r)
        for _ in range(n_it):
            ds = 1.0 / (2.0 * (1.0 + x * x) ** 1.5)  # S'(x), (n, n_wl)
            dxyz = np.einsum("nl,jl,lk->nkj", ds, basis, w)  # d XYZ_k / d c_j
            jac = _lab_jacobian(xyz, white) @ dxyz  # (n, 3, 3)
            jtj = np.einsum("nki,nkj->nij", jac, jac)
            jtr = np.einsum("nki,nk->ni", jac, r)
            a_mat = jtj + mu[:, None, None] * (np.eye(3) * (np.einsum("nii->ni", jtj)[:, :, None] + 1e-9))
            step = np.linalg.solve(a_mat, -jtr[..., None])[..., 0]
            c_new = c + step
            xyz_n, r_n, x_n = residual(c_new, lab_t)
            err_n = np.einsum("ij,ij->i", r_n, r_n)
            ok = err_n < err
            c[ok], xyz[ok], r[ok], x[ok], err[ok] = c_new[ok], xyz_n[ok], r_n[ok], x_n[ok], err_n[ok]
            mu = np.where(ok, mu * 0.3, mu * 10.0)
            mu = np.clip(mu, 1e-9, 1e9)
            if np.all(err < 1e-12):
                break
    return c.reshape(shape + (3,)), np.sqrt(err).reshape(shape)


# --------------------------------------------------------------------------- the per-illuminant table


@dataclass
class Upsampler:
    """Sigmoid-polynomial coefficients on the three cube faces for one illuminant."""

    illuminant: np.ndarray  # I(λ) on ``wavelengths``, scaled so Y(I) = 1
    wavelengths: np.ndarray
    rgb_from_xyz: np.ndarray  # XYZ (I's white has Y = 1) → illuminant-relative RGB, I → (1, 1, 1)
    coeffs: np.ndarray  # (3 faces, N, N, 3)
    residual_de: np.ndarray  # (3, N, N) CIELAB error of each node's fit
    grid: np.ndarray = field(repr=False)  # node values of the two minor channels, in [0, ½]

    @property
    def xyz_from_rgb(self) -> np.ndarray:
        return np.linalg.inv(self.rgb_from_xyz)

    def node_rgb(self) -> np.ndarray:
        """(3, N, N, 3) RGB of every node (largest channel ½ on its face)."""
        n = len(self.grid)
        a, b = np.meshgrid(self.grid, self.grid, indexing="ij")
        out = np.empty((3, n, n, 3))
        for face in range(3):
            others = [k for k in range(3) if k != face]
            out[face, ..., face] = 0.5
            out[face, ..., others[0]] = a
            out[face, ..., others[1]] = b
        return out

    def tabulate(self, weights) -> np.ndarray:
        """∫ r(λ) I(λ) w_k(λ) dλ at every node, for weights (K, n_wl) on ``wavelengths``: (3, N, N, K)."""
        w = np.atleast_2d(weights) * self.illuminant * np.gradient(self.wavelengths)
        return reflectance(self.coeffs, self.wavelengths) @ w.T

    def lookup(self, table, rgb) -> np.ndarray:
        """Interpolate a tabulated integral at illuminant-relative RGB (..., 3); returns (..., K).

        The result scales with brightness (2 × the largest channel), so it is the integral of
        the pixel's spectrum, not of a reflectance. Negative channels are clipped to 0.
        """
        rgb = np.maximum(np.asarray(rgb, np.float32), 0.0)
        m = rgb.max(axis=-1)
        face = rgb.argmax(axis=-1)
        scale = 2.0 * m
        safe = np.where(scale > 0, scale, 1.0)
        n = len(self.grid)
        # the two minor channels, in face order (the others of 0 are 1, 2; of 1: 0, 2; of 2: 0, 1)
        first = np.where(face == 0, rgb[..., 1], rgb[..., 0])
        second = np.where(face == 2, rgb[..., 1], rgb[..., 2])
        u = np.clip(first / safe, 0.0, 0.5) * (2 * (n - 1))
        v = np.clip(second / safe, 0.0, 0.5) * (2 * (n - 1))
        i0 = np.minimum(u.astype(np.int64), n - 2)
        j0 = np.minimum(v.astype(np.int64), n - 2)
        fu = (u - i0)[..., None]
        fv = (v - j0)[..., None]
        t = np.asarray(table, np.float32)
        val = ((1 - fu) * (1 - fv) * t[face, i0, j0] + fu * (1 - fv) * t[face, i0 + 1, j0]
               + (1 - fu) * fv * t[face, i0, j0 + 1] + fu * fv * t[face, i0 + 1, j0 + 1])
        return np.where((scale > 0)[..., None], val * scale[..., None], 0.0)

    def spectrum(self, rgb) -> np.ndarray:
        """The upsampled spectrum r(λ)·I(λ)·scale for RGB (..., 3) (coefficients interpolated)."""
        k = len(self.wavelengths)
        return self.lookup(self.tabulate(np.eye(k) / np.gradient(self.wavelengths)[:, None]), rgb)


def illuminant_spd(cct_k: float, wl=WAVELENGTHS) -> np.ndarray:
    """Blackbody at the given CCT, scaled so its photopic Y (with the CMFs used here) is 1."""
    e = units.blackbody(wl, cct_k)
    y = np.sum(spectral.cmf_xyz(wl)[1] * e * np.gradient(wl))
    return e / y


def build(illuminant, wl=WAVELENGTHS, n: int = GRID_N, primaries_xy=REC2020_XY) -> Upsampler:
    """Fit the coefficient table for an illuminant spectrum I(λ) on ``wl``."""
    illuminant = np.asarray(illuminant, float)
    illuminant = illuminant / np.sum(spectral.cmf_xyz(wl)[1] * illuminant * np.gradient(wl))
    white = _colour_weights(illuminant, wl).sum(axis=0)
    m = rgb_to_xyz_matrix(primaries_xy)
    # adapt the primaries' white to the illuminant (von Kries in RGB): I's XYZ → (1, 1, 1)
    xyz_from_rgb = m * np.linalg.solve(m, white)
    up = Upsampler(illuminant=illuminant, wavelengths=np.asarray(wl, float),
                   rgb_from_xyz=np.linalg.inv(xyz_from_rgb), coeffs=np.zeros((3, n, n, 3)),
                   residual_de=np.zeros((3, n, n)), grid=np.linspace(0.0, 0.5, n))
    target = up.node_rgb() @ xyz_from_rgb.T
    up.coeffs, up.residual_de = fit_coefficients(target, illuminant, wl)
    return up


def cache_dir() -> Path | None:
    """Folder for fitted tables: $FILMSIM_CACHE_DIR, else ~/.cache/film-sim; "" or "0"
    turns the disk cache off."""
    d = os.environ.get("FILMSIM_CACHE_DIR")
    if d in ("", "0"):
        return None
    return Path(d) if d else Path.home() / ".cache" / "film-sim"


def _cache_key(illuminant, wl, n) -> str:
    """Hash of everything the fit depends on: the illuminant, wavelengths, CMFs, grid size
    and this module's source (any code change refits)."""
    h = hashlib.sha256()
    for a in (illuminant, wl, spectral.cmf_xyz(wl), np.asarray(REC2020_XY, float)):
        h.update(np.ascontiguousarray(a, np.float64).tobytes())
    h.update(str(n).encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()[:24]


@lru_cache(maxsize=8)
def for_blackbody(cct_k: float, n: int = GRID_N) -> Upsampler:
    """Table for a blackbody illuminant (CCT rounded to 50 K by the caller), cached in
    memory and on disk (``cache_dir``): a fit takes about 5 s, a load a few ms. The stored
    coefficients are the fitted float64 values, so results are bit-identical either way."""
    spd = illuminant_spd(cct_k)
    folder = cache_dir()
    path = folder / f"upsample_{cct_k:.0f}K_{_cache_key(spd, WAVELENGTHS, n)}.npz" if folder else None
    if path is not None and path.exists():
        try:
            z = np.load(path)
            up = Upsampler(**{k: z[k] for k in z.files})
            if up.coeffs.shape == (3, n, n, 3):
                return up
        except (OSError, ValueError, TypeError, KeyError):
            pass  # unreadable: refit and overwrite
    up = build(spd, WAVELENGTHS, n)
    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
            np.savez(tmp, illuminant=up.illuminant, wavelengths=up.wavelengths, rgb_from_xyz=up.rgb_from_xyz,
                     coeffs=up.coeffs, residual_de=up.residual_de, grid=up.grid)
            os.replace(tmp, path)
        except OSError:
            pass  # read-only home etc.: keep the in-memory table only
    return up
