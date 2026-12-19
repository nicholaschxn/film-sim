"""Spectral upsampling (Jakob & Hanika 2019): reflectances that reproduce their colour."""

import numpy as np
import pytest

from filmsim import spectral, upsample

SRGB_XY = np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]])
TEST_N = 16  # a coarse table keeps the tests fast; the pipeline uses GRID_N = 64


@pytest.fixture(scope="module", params=[3200.0, 5500.0])
def up(request):
    return upsample.for_blackbody(request.param, TEST_N)


def srgb_matrix(up):
    """Linear sRGB → XYZ with white = the upsampler's illuminant (Y = 1)."""
    w = upsample._colour_weights(up.illuminant, up.wavelengths).sum(axis=0)
    m = upsample.rgb_to_xyz_matrix(SRGB_XY)
    return m * np.linalg.solve(m, w)


def test_reflectance_is_bounded():
    c = np.random.default_rng(0).normal(0, 50, (1000, 3))
    r = upsample.reflectance(c)
    assert r.min() >= 0 and r.max() <= 1


def test_rec2020_white_is_d65():
    m = upsample.rgb_to_xyz_matrix()
    np.testing.assert_allclose(m @ np.ones(3), [0.3127 / 0.3290, 1.0, (1 - 0.3127 - 0.3290) / 0.3290], rtol=1e-12)


def test_illuminant_has_unit_luminance(up):
    y = np.sum(spectral.cmf_xyz(up.wavelengths)[1] * up.illuminant * np.gradient(up.wavelengths))
    assert y == pytest.approx(1.0, rel=1e-12)


def test_direct_fit_reproduces_srgb_colours(up):
    m = srgb_matrix(up)
    rgb = np.random.default_rng(1).uniform(0, 1, (300, 3))
    target = rgb / (2 * rgb.max(axis=1, keepdims=True)) @ m.T
    c, de = upsample.fit_coefficients(target, up.illuminant)
    xyz = upsample.reflectance(c) @ upsample._colour_weights(up.illuminant, up.wavelengths)
    assert de.max() < 1e-4
    assert (np.abs(xyz - target).max(axis=1) / target[:, 1]).max() < 1e-5


def test_white_maps_to_the_illuminant(up):
    tab = up.tabulate(spectral.cmf_xyz(up.wavelengths))
    white = upsample._colour_weights(up.illuminant, up.wavelengths).sum(axis=0)
    np.testing.assert_allclose(up.lookup(tab, np.ones(3)), white, rtol=1e-5)
    np.testing.assert_allclose(up.rgb_from_xyz @ white, np.ones(3), rtol=1e-12)


@pytest.mark.parametrize("cct", [3200.0, 5500.0])
def test_table_lookup_reproduces_xyz(cct):
    """XYZ is linear in RGB, so bilinear interpolation of fitted nodes is exact (to float32).

    Uses the pipeline's 64-node table: on a coarse grid, cells next to the unfittable
    gamut-edge nodes reach into saturated sRGB colours."""
    up = upsample.for_blackbody(cct)
    m = srgb_matrix(up)
    rng = np.random.default_rng(2)
    rgb = rng.uniform(0, 1, (5000, 3)) * rng.uniform(0.01, 20, (5000, 1))
    xyz = rgb @ m.T
    tab = up.tabulate(spectral.cmf_xyz(up.wavelengths))
    got = up.lookup(tab, xyz @ up.rgb_from_xyz.T)
    assert (np.abs(got - xyz).max(axis=1) / xyz[:, 1]).max() < 1e-5


def test_lookup_scales_with_brightness_and_clips(up):
    tab = up.tabulate(spectral.cmf_xyz(up.wavelengths))
    rgb = np.array([[0.3, 0.2, 0.05], [0.0, 0.0, 0.0], [0.4, -0.1, 0.2]])
    got = up.lookup(tab, rgb)
    np.testing.assert_allclose(up.lookup(tab, 7 * rgb[:1]), 7 * got[:1], rtol=1e-5)
    np.testing.assert_array_equal(got[1], 0.0)
    np.testing.assert_allclose(got[2], up.lookup(tab, [0.4, 0.0, 0.2]), rtol=1e-6)


def test_node_fits_fail_only_outside_real_surface_colours(up):
    """Unfitted nodes are near the Rec.2020 primaries, which no reflectance can reach."""
    bad = up.residual_de > 0.01
    assert bad.mean() < 0.05
    rgb = up.node_rgb()[bad]
    assert (rgb.min(axis=-1) < 0.05).all()  # all on the gamut's edge (a minor channel near 0)


def test_disk_cache_is_bit_identical(tmp_path, monkeypatch):
    """Step 15: a table loaded from the disk cache equals the fitted one exactly."""
    monkeypatch.setenv("FILMSIM_CACHE_DIR", str(tmp_path))
    fresh = upsample.for_blackbody.__wrapped__(4000.0)
    assert len(list(tmp_path.glob("upsample_4000K_*.npz"))) == 1
    loaded = upsample.for_blackbody.__wrapped__(4000.0)
    for name in ("illuminant", "wavelengths", "rgb_from_xyz", "coeffs", "residual_de", "grid"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(fresh, name))
    monkeypatch.setenv("FILMSIM_CACHE_DIR", "0")
    assert upsample.cache_dir() is None
