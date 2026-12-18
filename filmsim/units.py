"""Physical unit conversions.

Exposure is specified in lux-seconds (photometric). The grain model needs photon
counts, so we convert lux-seconds to photons per µm² for a given illuminant.

The conversion uses:
- CIE 1924 photopic luminous efficiency V(λ) (tabulated at 10 nm below; the standard
  values reproduced in CIE 018:2019 / ISO 23539:2005).
- 683 lm/W at the V(λ) peak (SI definition of the candela).
- A blackbody spectrum as the illuminant (5500 K approximates the "daylight"
  sensitometer exposure in the Kodak datasheets; 3200 K for tungsten).

Only photons inside `band_nm` are counted. Double-X 5222's spectral sensitivity is
plotted over 400-670 nm (H-1-5222 p.3), so the default band is 400-700 nm. The result
is a unit conversion only: the film's spectral response and absorption are absorbed
into the fitted quantum efficiency, so the constant's exact value does not change the
fitted curves.
"""

from __future__ import annotations

import numpy as np

H_PLANCK = 6.62607015e-34  # J s
C_LIGHT = 2.99792458e8  # m / s
K_BOLTZMANN = 1.380649e-23  # J / K
KM = 683.0  # lm / W

# CIE 1924 photopic V(λ), 380-780 nm at 10 nm
_V_NM = np.arange(380, 781, 10)
_V = np.array([
    0.000039, 0.00012, 0.0004, 0.0012, 0.0040, 0.0116, 0.023, 0.038, 0.060, 0.09098,
    0.13902, 0.20802, 0.323, 0.503, 0.710, 0.862, 0.954, 0.99495, 0.995, 0.952,
    0.870, 0.757, 0.631, 0.503, 0.381, 0.265, 0.175, 0.107, 0.061, 0.032,
    0.017, 0.00821, 0.004102, 0.002091, 0.001047, 0.00052, 0.000249, 0.00012, 0.00006, 0.00003,
    0.000015,
])


def photopic_v(wavelength_nm):
    """CIE 1924 photopic luminous efficiency, linearly interpolated (0 outside 380-780 nm)."""
    return np.interp(wavelength_nm, _V_NM, _V, left=0.0, right=0.0)


def blackbody(wavelength_nm, temperature_k):
    """Planck spectral radiance (arbitrary scale) at the given wavelengths."""
    lam = np.asarray(wavelength_nm, float) * 1e-9
    return 1.0 / (lam**5 * np.expm1(H_PLANCK * C_LIGHT / (lam * K_BOLTZMANN * temperature_k)))


def photons_per_um2_per_lux_s(temperature_k: float = 5500.0, band_nm=(400.0, 700.0)) -> float:
    """Photons per µm² delivered by 1 lux-second of blackbody light, counted within band_nm."""
    wl = np.arange(360.0, 830.0 + 0.5, 0.5)
    spd = blackbody(wl, temperature_k)  # W / (m² nm), arbitrary scale
    lux_per_unit = KM * np.trapezoid(spd * photopic_v(wl), wl)  # lux for this irradiance scale
    inband = (wl >= band_nm[0]) & (wl <= band_nm[1])
    photon_energy = H_PLANCK * C_LIGHT / (wl * 1e-9)  # J
    photons_per_m2_s = np.trapezoid(np.where(inband, spd / photon_energy, 0.0), wl)
    return photons_per_m2_s / lux_per_unit * 1e-12  # per µm² per lux-s


PHOTONS_PER_UM2_PER_LUX_S_DAYLIGHT = photons_per_um2_per_lux_s(5500.0)
PHOTONS_PER_UM2_PER_LUX_S_TUNGSTEN = photons_per_um2_per_lux_s(3200.0)
