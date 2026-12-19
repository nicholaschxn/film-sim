"""Three-layer spectral exposure of VISION3 500T 5219 (Step 10 checkpoint)."""

import numpy as np
import pytest

from filmsim import datasheet, layers, pipeline, rawfile, units

WL = layers.WL
TUNGSTEN = units.blackbody(WL, 3200.0)
DAYLIGHT = units.blackbody(WL, 5500.0)


def test_filter_csvs_name_their_source():
    names = set()
    for path in layers.FILTER_CSVS:
        notes = " ".join(datasheet.source_notes(path))
        assert "kodak.com" in notes and "WRATTEN" in notes
        d = datasheet.load_csv(path)
        names |= set(d["filter"])
        np.testing.assert_allclose(d["transmittance"].astype(float),
                                   10 ** -d["diffuse_density"].astype(float), rtol=2e-3)
    assert {"85", "85B", "85C", "80A"} <= names


def test_80a_filter_factor_is_about_two_stops():
    """Kodak's 80A converts 3200 K to daylight balance at a nominal 2-stop factor; its
    photopic transmittance under 3200 K is −1.84 stops."""
    y = layers._photopic(WL)
    t = np.trapezoid(TUNGSTEN * y * layers.filter_transmittance("80A", WL), WL) / np.trapezoid(TUNGSTEN * y, WL)
    assert np.log2(t) == pytest.approx(-2.0, abs=0.2)


def test_no85_filter_factor_is_two_thirds_stop():
    """Kodak gives the No. 85 a ⅔-stop filter factor; its photopic transmittance agrees."""
    y = layers._photopic(WL)
    t = np.trapezoid(DAYLIGHT * y * layers.filter_transmittance("85", WL), WL) / np.trapezoid(DAYLIGHT * y, WL)
    assert np.log2(t) == pytest.approx(-2 / 3, abs=0.05)


def test_unknown_filter_raises():
    with pytest.raises(KeyError):
        layers.filter_transmittance("81A", WL)


def test_sensitivity_is_zero_outside_the_data():
    s = layers.layer_sensitivity(np.array([300.0, 360.0, 800.0]))
    np.testing.assert_array_equal(s, 0.0)


def test_tungsten_is_the_reference():
    np.testing.assert_allclose(layers.relative_speed(TUNGSTEN), 1.0, rtol=1e-12)
    assert layers.predicted_ei(TUNGSTEN) == pytest.approx(layers.EI_TUNGSTEN)


def test_daylight_with_no85_matches_kodak_ei_within_a_third_stop():
    ei = layers.predicted_ei(DAYLIGHT, filter_name="85")
    assert abs(np.log2(ei / layers.EI_DAYLIGHT_85)) < 1 / 3


def test_daylight_without_filter_overexposes_blue():
    s = np.log2(layers.relative_speed(DAYLIGHT))
    assert s[0] > 1.0 and s[2] < -0.3  # tungsten film in daylight: blue cast


def test_balance_of_spectral_and_characteristic_graphs():
    """The two graphs agree for G and R; the blue layer reads 0.2 log E fast on the spectral
    graph (a documented finding, likely interimage effects). Layer exposures are in 3200 K-
    equivalent units, so the pipeline does not depend on this gap."""
    b = layers.balance_at_3200k()
    diff = {k: p - r for k, (p, r) in b.items()}
    assert abs(diff["G"]) < 0.1 and abs(diff["R"]) < 0.1
    assert -0.25 < diff["B"] < -0.15


def test_grey_under_tungsten_exposes_all_layers_equally():
    up, table = layers.exposure_table(3200.0)
    out = up.lookup(table, np.full(3, 0.18))
    np.testing.assert_allclose(out, 0.18, rtol=1e-4)


def test_layer_exposure_maps_meter_anchor():
    """A uniform grey frame under 3200 K: every layer gets the metered exposure q·K/EI."""
    up, _ = layers.exposure_table(3200.0)
    white = up.xyz_from_rgb @ np.ones(3)  # the illuminant's XYZ, Y = 1
    px = np.empty((8, 12, 3), np.uint16)
    px[:] = 1000
    img = rawfile.LinearImage(pixels=px, white=4000.0, camera_to_xyz=np.diag(white), neutral_cct_k=3210.0)
    h, info = layers.layer_exposure_maps(img, ei=500, meter_step=1)
    assert info["cct_k"] == 3200.0
    assert h.shape == (8, 12, 3) and h.dtype == np.float32
    np.testing.assert_allclose(h, pipeline.metered_exposure(500), rtol=1e-4)
    h2, _ = layers.layer_exposure_maps(img, ei=500, ev=1.0, meter_step=1, step=2)
    assert h2.shape == (4, 6, 3)
    np.testing.assert_allclose(h2, 2 * pipeline.metered_exposure(500), rtol=1e-4)


def test_layer_exposure_maps_binning():
    """Binning averages camera pixels before the spectral lookup: on a frame of constant
    2 x 2 blocks it equals subsampling."""
    rng = np.random.default_rng(3)
    blocks = rng.integers(200, 3800, size=(5, 7, 3)).astype(np.uint16)
    px = np.repeat(np.repeat(blocks, 2, axis=0), 2, axis=1)
    img = rawfile.LinearImage(pixels=px, white=4000.0, camera_to_xyz=np.eye(3), neutral_cct_k=5000.0)
    hb, _ = layers.layer_exposure_maps(img, ei=500, meter_step=1, binning=2)
    hs, _ = layers.layer_exposure_maps(img, ei=500, meter_step=1, step=2)
    assert hb.shape == (5, 7, 3)
    np.testing.assert_allclose(hb, hs, rtol=1e-6)
    with pytest.raises(ValueError):
        layers.layer_exposure_maps(img, binning=2, step=2)
