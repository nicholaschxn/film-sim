"""Halation (Step 13): light reflected at the back of the film base re-exposing the emulsion.

Light that passes all the way through the emulsion enters the base. At the base's back
surface part of it is reflected and comes back up into the emulsion at a distance
r = 2 t tan θ from where it went in (t: base thickness, θ: angle in the base). Light
the emulsion has scattered arrives at all angles; beyond the critical angle
θc = asin(1/n) it is totally reflected, which puts a bright ring at r_c = 2 t tan θc
(about 0.24 mm here) with a fading tail outside it. Image-forming light arrives inside
the lens cone and is reflected only by Fresnel (~4%), into a small disc.

Rem-jet, the carbon backing of 5219, sits in optical contact with the base and absorbs
that light, so with rem-jet there is no total reflection and next to no halation (the
default). CineStill-style halation is the same film without rem-jet (``REMJET_REMOVED``).

Per layer k the light reaching the base is a fraction T_k of the light the layer
records (its own spectral band), so

    H_k → H_k + T_k · (K ⊛ H_k),

with K the reflection kernel (integral = the fraction reflected). It is applied in
linear exposure, after scattering and before development adjacency (``develop_colour``).

**Unfitted.** Kodak publishes no halation data. Every number here is a physical prior:

- base thickness 130 µm: typical 35 mm acetate motion-picture base (0.12–0.14 mm); not
  stated in H-1-5219;
- refractive index 1.48 (cellulose triacetate);
- diffuse fraction 0.5: the share of light reaching the base that the emulsion has
  scattered (Lambertian); the rest stays inside the lens cone;
- T = (B 0, G 0.05, R 0.25): the red layer is at the bottom and red light is absorbed
  least on the way down; blue never gets past the yellow filter. The G/R ratio sets the
  orange tint of the halo;
- rem-jet: reflectance 0.001 with no total reflection (an absorbing, index-matched
  backing);
- a single reflection (further bounces between emulsion and base are ignored).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Halation:
    base_thickness_um: float = 130.0
    refractive_index: float = 1.48
    diffuse_fraction: float = 0.5
    layer_transmission: tuple[float, float, float] = (0.0, 0.05, 0.25)  # B, G, R
    remjet: bool = True
    remjet_reflectance: float = 1e-3
    lens_f_number: float = 2.0  # sets the cone of the image-forming (specular) light
    max_radius_um: float = 1500.0  # the tail beyond is dropped (~6% of the totally reflected light)
    strength: float = 1.0  # user scale on all of T

    # ----------------------------------------------------------------- optics
    def reflectance(self, theta) -> np.ndarray:
        """Reflectance at the base's back surface for light at angle θ (radians) in the base."""
        th = np.asarray(theta, float)
        if self.remjet:
            return np.full(th.shape, self.remjet_reflectance)
        n = self.refractive_index
        s = n * np.sin(th)
        ci = np.cos(th)
        ct = np.sqrt(np.clip(1.0 - s * s, 0.0, None))
        rs = ((n * ci - ct) / (n * ci + ct)) ** 2
        rp = ((n * ct - ci) / (n * ct + ci)) ** 2
        return np.where(s >= 1.0, 1.0, 0.5 * (rs + rp))

    @property
    def critical_radius_um(self) -> float:
        tc = np.arcsin(1.0 / self.refractive_index)
        return float(2 * self.base_thickness_um * np.tan(tc))

    @property
    def specular_radius_um(self) -> float:
        half = np.arctan(1.0 / (2.0 * self.lens_f_number))
        return float(2 * self.base_thickness_um * np.tan(np.arcsin(np.sin(half) / self.refractive_index)))

    def radial_density(self, r_um) -> np.ndarray:
        """Diffuse kernel: reflected fraction per µm² at radius r (Lambertian light in the base).

        Power per angle 2 cos θ sin θ dθ lands at r = 2 t tan θ, so per unit area
        k(r) = R(θ) 2 cos θ sin θ / (2π r dr/dθ), with dr/dθ = 2t / cos²θ.
        """
        r = np.asarray(r_um, float)
        t = self.base_thickness_um
        th = np.arctan(r / (2 * t))
        rr = np.maximum(r, 1e-9)
        k = self.reflectance(th) * 2 * np.cos(th) ** 3 * np.sin(th) / (2 * np.pi * rr * 2 * t)
        return np.where(r <= self.max_radius_um, k, 0.0)

    def reflected_fraction(self) -> dict:
        """Energy in each part of the kernel (per unit light reaching the base)."""
        th_max = np.arctan(self.max_radius_um / (2 * self.base_thickness_um))
        th = np.linspace(0.0, th_max, 20001)
        diffuse = np.trapezoid(self.reflectance(th) * 2 * np.cos(th) * np.sin(th), th)
        spec = float(self.reflectance(0.0))
        return dict(diffuse=float(self.diffuse_fraction * diffuse), specular=float((1 - self.diffuse_fraction) * spec),
                    total=float(self.diffuse_fraction * diffuse + (1 - self.diffuse_fraction) * spec))

    # ----------------------------------------------------------------- kernel on a pixel grid
    def margin_px(self, pixel_um: float) -> int:
        return int(np.ceil(self.max_radius_um / pixel_um))

    def kernel(self, pixel_um: float, supersample: int = 5) -> np.ndarray:
        """K on the pixel grid, (2m+1)², as the fraction of a pixel's light reflected into each
        pixel (sum = ``reflected_fraction()['total']``). Each pixel averages the radial density
        over ``supersample``² points, so the ring is not aliased."""
        m = self.margin_px(pixel_um)
        off = (np.arange(supersample) + 0.5) / supersample - 0.5
        ax = (np.arange(-m, m + 1)[:, None] + off[None, :]).ravel() * pixel_um
        r = np.hypot(ax[:, None], ax[None, :])
        k = self.radial_density(r).reshape(2 * m + 1, supersample, 2 * m + 1, supersample).mean(axis=(1, 3))
        k *= pixel_um**2 * self.diffuse_fraction
        # small radii: the 1/r density is integrable but badly sampled; give the centre pixel the
        # exact energy inside its own area (a disc of the same area)
        r0 = pixel_um / np.sqrt(np.pi)
        th0 = np.arctan(r0 / (2 * self.base_thickness_um))
        th = np.linspace(0.0, th0, 201)
        k[m, m] = self.diffuse_fraction * np.trapezoid(self.reflectance(th) * 2 * np.cos(th) * np.sin(th), th)
        # specular part: a uniform disc of the lens cone's footprint
        rs = self.specular_radius_um
        disc = (r <= rs).reshape(2 * m + 1, supersample, 2 * m + 1, supersample).mean(axis=(1, 3))
        if disc.sum() == 0:
            disc[m, m] = 1.0
        k += (1 - self.diffuse_fraction) * float(self.reflectance(0.0)) * disc / disc.sum()
        return k

    # ----------------------------------------------------------------- application
    def apply(self, H: np.ndarray, pixel_um: float, mode: str = "reflect") -> np.ndarray:
        """Layer exposures (h, w, 3), order B, G, R, with the halation light added.

        ``mode``: edge handling of the padding ("reflect" for photos, "wrap" for periodic
        patterns). Convolution is by FFT, so crops carrying ``margin_px`` of extra input agree
        with the full frame to rounding (~1e-15 relative), not bit for bit.
        """
        from scipy.signal import fftconvolve

        H = np.asarray(H, np.float64)
        T = np.asarray(self.layer_transmission, float) * self.strength
        if not np.any(T > 0):
            return H.copy()
        k = self.kernel(pixel_um)
        m = k.shape[0] // 2
        out = H.copy()
        for c in np.nonzero(T > 0)[0]:
            pad = np.pad(H[..., c], m, mode=mode)
            out[..., c] += T[c] * fftconvolve(pad, k, mode="valid")
        return out

    def uniform_gain(self) -> np.ndarray:
        """Factor on each layer's exposure for a uniform field: 1 + T_k · reflected fraction."""
        return 1.0 + np.asarray(self.layer_transmission, float) * self.strength * self.reflected_fraction()["total"]


REMJET = Halation()  # the default: rem-jet backing, as in the datasheet
REMJET_REMOVED = replace(Halation(), remjet=False)  # CineStill-style
