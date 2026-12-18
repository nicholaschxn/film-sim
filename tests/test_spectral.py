import numpy as np
import pytest

from filmsim import spectral, units


def test_cmf_y_matches_tabulated_v():
    wl = np.arange(380.0, 781.0, 10.0)
    assert np.max(np.abs(spectral.cmf_xyz(wl)[1] - units.photopic_v(wl))) < 0.01


def test_weights_reproduce_photopic_lux_in_daylight():
    xyz = spectral.blackbody_xyz(spectral.FIT_TEMPERATURE_K)
    assert spectral.xyz_weights() @ xyz == pytest.approx(xyz[1], rel=1e-12)


def test_tungsten_speed_matches_datasheet_exposure_indices():
    # H-1-5222 p.1: EI 250 daylight, 200 tungsten (3200 K) -> ratio 0.8. EIs are rounded to
    # 1/3 stop (a factor 1.26), so allow about half of that either way.
    ratio = spectral.film_to_photopic_ratio(3200.0)
    assert ratio == pytest.approx(200 / 250, rel=0.06)
    # and the XYZ approximation agrees with integrating the sensitivity curve directly
    assert ratio == pytest.approx(spectral.film_to_photopic_ratio(3200.0, exact=True), rel=0.01)


def test_panchromatic_more_blue_than_eye():
    # Double-X peaks in the blue (~430 nm): a bluer source exposes it more per lux.
    assert spectral.film_to_photopic_ratio(8000.0) > 1.0 > spectral.film_to_photopic_ratio(4000.0)
