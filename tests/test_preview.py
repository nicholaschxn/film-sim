"""Step 8 statistical preview: exact pixel statistics of the lattice renderer, on CPU."""

from pathlib import Path

import numpy as np
import pytest

from filmsim import fit, measure, model, pipeline, preview, rawfile, spectral, spread

STOCK = fit.from_json(pipeline.TONE_FIT_JSON)
T_DEV = 6.5


def daylight_image(rgb01: np.ndarray) -> rawfile.LinearImage:
    """A synthetic linear image whose neutral is 5500 K daylight (as in test_pipeline)."""
    xyz = spectral.blackbody_xyz(5500.0)
    pixels = np.round(np.asarray(rgb01) * 65535).astype(np.uint16)
    return rawfile.LinearImage(pixels, 65535.0, np.diag(xyz / xyz[1]), metadata={"source": "synthetic"})


def test_pixel_covariance_matches_brute_force_lattice_sum():
    """The (L − |k|) multiplicity sum equals the plain double sum over lattice points."""
    p, L = 1.2, 4
    le = model.log_exposure_for_net_density(1.0, STOCK, T_DEV)
    T, cov = preview.pixel_covariance(le, STOCK, T_DEV, p, L)
    R = cov.shape[0] // 2
    c = (np.arange(L) + 0.5) / L * p
    py, px = (v.ravel() for v in np.meshgrid(c, c, indexing="ij"))
    reach = preview.covariance_range_um(STOCK, T_DEV)
    d_grid = np.linspace(0.0, reach, 2001)
    c_grid = model.transmittance_covariance(d_grid, le, STOCK, T_DEV)
    for m, n in [(0, 0), (0, 1), (1, 1), (2, 1)]:
        d = np.hypot(py[:, None] - (py[None, :] + m * p), px[:, None] - (px[None, :] + n * p))
        brute = np.mean(np.interp(d, d_grid, c_grid, right=0.0))
        expected = cov[R + m, R + n] if max(m, n) <= R else 0.0
        assert expected == pytest.approx(brute, rel=1e-9, abs=1e-15)
    assert T == pytest.approx(0.1, rel=1e-6)


def test_correlation_kernel_reproduces_correlation():
    rho = np.array([[0.01, 0.08, 0.01], [0.08, 1.0, 0.08], [0.01, 0.08, 0.01]])
    k = preview.correlation_kernel(rho)
    assert np.sum(k**2) == pytest.approx(1.0)
    from scipy.signal import correlate2d

    ach = correlate2d(k, k)[1:4, 1:4]
    np.testing.assert_allclose(ach, rho, atol=2e-3)


@pytest.mark.parametrize("net_d", [0.3, 1.0, 1.6])
def test_patch_mean_and_covariance(net_d):
    """Mean density and pixel covariance of a uniform patch match the Boolean model."""
    p, L, n = 4.46, 23, 384
    le = model.log_exposure_for_net_density(net_d, STOCK, T_DEV)
    T0, cov = preview.pixel_covariance(le, STOCK, T_DEV, p, L)
    r = preview.render(10.0**le, STOCK, T_DEV, p, shape=(n, n), seed=7, lattice=L)
    pd = measure.patch_density(r.transmittance)
    expected_d = float(model.density(np.array([le]), STOCK, T_DEV)[0])
    assert abs(pd.density - expected_d) < 4 * pd.stderr
    T = r.grain_transmittance.astype(float)
    c = T - T.mean()
    var = c.var()
    assert var == pytest.approx(cov[1, 1], rel=0.02)  # sampling error ≈ 0.4%
    cx = 0.5 * (np.mean(c[:, 1:] * c[:, :-1]) + np.mean(c[1:] * c[:-1]))
    assert cx == pytest.approx(cov[1, 2], abs=4 * var / n)  # se of a lag covariance ≈ var / n


def test_rms_granularity_matches_kodak_condition():
    """Through Kodak's 48 µm aperture at net D 1.0 the preview gives the calibrated 14."""
    p, L, n = 1.0, 5, 1024
    le = model.log_exposure_for_net_density(1.0, STOCK, T_DEV)
    r = preview.render(10.0**le, STOCK, T_DEV, p, shape=(n, n), seed=2, lattice=L)
    g = measure.aperture_granularity(r.transmittance, p)
    assert 1000 * g.sigma_d == pytest.approx(1000 * model.rms_granularity(STOCK, T_DEV), abs=3000 * g.stderr)


def test_deterministic_and_crops_join():
    yy, xx = np.indices((70, 90))
    H = 10 ** (-2.2 + 0.4 * np.sin(xx / 1.3) + 0.4 * np.cos(yy / 1.1))
    rend = preview.PreviewRenderer()
    a = rend(H, STOCK, T_DEV, 2.0, seed=5, lattice=10).density
    b = rend(H, STOCK, T_DEV, 2.0, seed=5, lattice=10).density
    np.testing.assert_array_equal(a, b)
    crop = rend(H, STOCK, T_DEV, 2.0, shape=(20, 30), exposure_offset=(13, 41), origin_px=(13, 41), seed=5,
                lattice=10).density
    np.testing.assert_array_equal(crop, a[13:33, 41:71])
    assert not np.array_equal(rend(H, STOCK, T_DEV, 2.0, seed=6, lattice=10).density, a)


def test_develop_preview_strips_and_crops_match(tmp_path: Path):
    """Preview through the pipeline: strip size and crops don't change pixels."""
    import tifffile

    sp = spread.Spread((1.0, 2.0), (0.5, 0.5), 0.3, 5.0)
    yy, xx = np.indices((60, 80))
    y = 0.02 + 0.3 * ((xx // 9 + yy // 7) % 2)
    img = daylight_image(np.repeat(y[..., None], 3, axis=2))
    kw = dict(film_long_edge_mm=0.08, spread_model=sp, preview=True, log=lambda *a: None)
    rep = pipeline.develop(img, tmp_path / "full.tif", strip_rows=60, **kw)
    assert rep.renderer == "preview"
    a = tifffile.imread(tmp_path / "full.tif")
    pipeline.develop(img, tmp_path / "strips.tif", strip_rows=7, **kw)
    np.testing.assert_array_equal(tifffile.imread(tmp_path / "strips.tif"), a)
    pipeline.develop(img, tmp_path / "crop.tif", crop=(30, 25, 20, 15), strip_rows=4, **kw)
    np.testing.assert_array_equal(tifffile.imread(tmp_path / "crop.tif"), a[25:40, 30:50])


# --------------------------------------------------------------------------- Step 15: box pixels, colour


def test_box_aperture_is_the_lattice_limit():
    """Box-aperture pixel covariance equals the lattice formula as L grows (L = 96 here)."""
    le = model.log_exposure_for_net_density(1.0, STOCK, T_DEV)
    p = 4.46
    _, box = preview.pixel_covariance(le, STOCK, T_DEV, p, None)
    _, lat = preview.pixel_covariance(le, STOCK, T_DEV, p, 96)
    R, RL = box.shape[0] // 2, lat.shape[0] // 2
    assert box[R, R] == pytest.approx(lat[RL, RL], rel=2e-3)
    assert box[R, R + 1] == pytest.approx(lat[RL, RL + 1], rel=5e-3)
    assert box[R + 1, R + 1] == pytest.approx(lat[RL + 1, RL + 1], rel=2e-2)


def test_crop_kernels_keeps_unit_energy():
    yy, xx = np.mgrid[-3:4, -3:4]
    k = np.exp(-(xx**2 + yy**2) / 1.2)[None]  # rings 2-3 carry < 1e-3 of the energy
    k = k / np.sqrt(np.sum(k**2))
    c = preview.crop_kernels(k, tol=1e-3)
    assert c.shape == (1, 5, 5) or c.shape == (1, 3, 3)
    assert np.sum(c**2) == pytest.approx(1.0)
    np.testing.assert_allclose(c[0] / c[0].max(), (k[0] / k[0].max())[3 - c.shape[1] // 2:4 + c.shape[1] // 2,
                                                                      3 - c.shape[1] // 2:4 + c.shape[1] // 2])


@pytest.fixture(scope="module")
def colour_stock():
    from filmsim import develop_colour as dc

    return dc.load_5219().stock


@pytest.mark.parametrize("le", [-2.5, -1.6, -0.5])
def test_colour_preview_matches_each_layers_statistics(colour_stock, le):
    """Per layer: mean transmittance and box-pixel variance of the colour preview match the
    Boolean model; dye amounts follow render_colour's convention."""
    from filmsim import render_colour as rc

    p, n = 6.0, 256
    r = rc.render(np.full(3, 10.0**le), colour_stock, p, shape=(n, n), seed=3, backend="preview", lattice=None)
    for k, layer in enumerate(colour_stock.layers):
        t = r.layer_transmittance[..., k].astype(float)
        T0, cov = preview.pixel_covariance(le, layer, colour_stock.time_min, p, None,
                                           reach_um=preview.box_reach_um(layer, colour_stock.time_min))
        R = cov.shape[0] // 2
        want_d = float(model.density(np.array([le]), layer, colour_stock.time_min)[0])
        assert -np.log10(t.mean()) == pytest.approx(want_d, abs=2e-3)
        tg = t / 10.0 ** -layer.development(colour_stock.time_min).base_fog_density
        assert tg.var() == pytest.approx(cov[R, R], rel=0.03)
    np.testing.assert_allclose(r.dye_amounts, -np.log10(r.layer_transmittance) - colour_stock.fog_grain_amounts(),
                               atol=1e-6)


def test_colour_preview_layers_are_independent(colour_stock):
    from filmsim import render_colour as rc

    r = rc.render(np.full(3, 10.0**-1.6), colour_stock, 6.0, shape=(256, 256), seed=1, backend="preview",
                  lattice=None)
    x = r.dye_amounts - r.dye_amounts.mean(axis=(0, 1))
    corr = np.corrcoef(x.reshape(-1, 3).T)
    assert np.max(np.abs(corr[np.triu_indices(3, 1)])) < 0.02
