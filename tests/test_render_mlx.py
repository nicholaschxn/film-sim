"""Step 5 checkpoint: the MLX/Metal renderer matches the NumPy reference.

GPU-only: skipped automatically where MLX is unavailable (e.g. GitHub Actions on Linux).
"""

import numpy as np
import pytest
from scipy.special import gammainc
from scipy.stats import chi2

mx = pytest.importorskip("mlx.core")

from filmsim import fit, measure, model, render_mlx as M, render_ref as R  # noqa: E402
from filmsim.datasheet import DATA_DIR  # noqa: E402

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def stock():
    return fit.from_json(DATA_DIR / "double_x_5222/tone_fit.json")


def covered_counts(res, n):
    return np.rint((1.0 - res.grain_transmittance) * n).astype(int)


def test_poisson_tail_matches_scipy():
    a = np.concatenate([np.arange(1, 40), np.round(np.geomspace(40, 3e5, 60))])
    lam_rel = np.linspace(-8, 8, 81)
    A, Z = np.meshgrid(a, lam_rel, indexing="ij")
    lam = np.maximum(A + Z * np.sqrt(A) + 0.3 * Z, 1e-3)
    lam = np.concatenate([lam.ravel(), np.geomspace(1e-4, 50, 200)])
    A = np.concatenate([A.ravel(), np.full(200, 3.0)])
    got = M.poisson_tail_ge_gpu(A, lam).astype(np.float64)
    want = gammainc(A, lam.astype(np.float32).astype(np.float64))
    u_min = 0.5 * 2.0**-23
    # where the hashed uniform can tell the difference, values must agree closely
    mid = (want > u_min) & (want < 1 - u_min)
    assert np.max(np.abs(got[mid] - want[mid]) / np.maximum(want[mid], 1e-3)) < 2e-4
    # shortcuts may only return 0 / 1 where the decision cannot differ
    assert np.all(want[got == 0.0] < u_min)
    assert np.all(want[got == 1.0] > 1 - u_min)


CASES = [
    # (dev time, pixel µm, origin px, sampling kwargs)
    (6.5, 6.0, (0, 0), dict(sampling="lattice", lattice=30)),
    (4.0, 6.0, (3990, 5950), dict(sampling="lattice", lattice=30)),
    (12.0, 2.0, (-300, 120), dict(sampling="lattice", lattice=10)),
    (9.0, 0.5, (0, 0), dict(sampling="gaussian", n_samples=24)),
    (6.5, 6.0, (2000, 0), dict(sampling="gaussian", n_samples=16)),
]


@pytest.mark.parametrize("t,pix,origin,kw", CASES)
def test_matches_reference_pixel_by_pixel(stock, t, pix, origin, kw):
    yy, xx = np.indices((32, 32))
    H = 10 ** (-2.8 + 2.6 * xx / 31) * (1 + 0.3 * np.sin(yy / 4))  # gradient exposure map
    a = R.render(H, stock, t, pix, origin_px=origin, seed=21, **kw)
    b = M.render(H, stock, t, pix, origin_px=origin, seed=21, **kw)
    n = b.stats["points_per_pixel"]
    d = np.abs(covered_counts(a, n) - covered_counts(b, n))
    # identical up to rare float32-vs-float64 rounding at a disc edge (one sample point)
    assert d.max() <= 1
    assert np.mean(d > 0) <= 0.005


@pytest.mark.parametrize("pix,kw", [(6.0, {}), (0.7, dict(sampling="gaussian", n_samples=8))])
def test_bands_join_exactly(stock, pix, kw):
    yy, xx = np.indices((40, 24))
    H = 10 ** (-2.2 + 0.4 * np.sin(xx / 1.3) + 0.4 * np.cos(yy / 1.1))  # varies pixel to pixel
    a = M.render(H, stock, 6.5, pix, seed=5, band_rows=256, **kw)
    b = M.render(H, stock, 6.5, pix, seed=5, band_rows=7, **kw)
    assert np.array_equal(a.grain_transmittance, b.grain_transmittance)


def test_exposure_margin_matches_reference(stock):
    pix, t = 0.7, 9.0
    yy, xx = np.indices((30, 40))
    H = 10 ** (-2.2 + 0.4 * np.sin(xx / 1.3) + 0.4 * np.cos(yy / 1.1))
    kw = dict(sampling="gaussian", n_samples=16, seed=3, origin_px=(9, 11), exposure_offset=(4, 6),
              shape=(20, 25))
    a, b = R.render(H, stock, t, pix, **kw), M.render(H, stock, t, pix, band_rows=6, **kw)
    d = np.abs(covered_counts(a, 16) - covered_counts(b, 16))
    assert d.max() <= 1 and np.mean(d > 0) <= 0.005


def test_deterministic(stock):
    a = M.render(0.03, stock, 6.5, 6.0, shape=(24, 24), seed=8)
    b = M.render(0.03, stock, 6.5, 6.0, shape=(24, 24), seed=8)
    c = M.render(0.03, stock, 6.5, 6.0, shape=(24, 24), seed=9)
    assert np.array_equal(a.transmittance, b.transmittance)
    assert not np.array_equal(a.transmittance, c.transmittance)


def test_mlx_wedge_matches_model(stock):
    steps = np.round(np.arange(-3.0, 0.0 + 1e-9, 0.3), 2)
    z = []
    for i, lh in enumerate(steps):
        m = measure.patch_density(M.render(10**lh, stock, 6.5, 6.0, shape=(128, 128), seed=9000 + i).transmittance)
        z.append((m.density - float(model.density(np.array([lh]), stock, 6.5, 64)[0])) / m.stderr)
    z = np.array(z)
    assert np.max(np.abs(z)) < 4 and chi2.sf(np.sum(z**2), z.size) > 1e-3


def test_rendered_granularity_matches_analytic(stock):
    """Step 7: RMS density through a 48 µm aperture on rendered grain vs model.rms_granularity."""
    le = model.log_exposure_for_net_density(1.0, stock, 6.5)
    g = [measure.aperture_granularity(M.render(10**le, stock, 6.5, 1.0, shape=(1536, 1536), seed=300 + i,
                                               lattice=5).transmittance, 1.0).sigma_d for i in range(6)]
    se = np.std(g, ddof=1) / np.sqrt(len(g))
    want = model.rms_granularity(stock, 6.5)
    assert abs(np.mean(g) - want) < max(4 * se, 0.01 * want)


def test_fast_development_decision_matches_exact():
    """Step 8: Peizer-Pratt fast path + exact fallback gives the same decision as
    u < poisson_tail_ge(a, lam), with u on the hash's uniform grid and concentrated near
    the threshold (where a wrong shortcut would show)."""
    rng = np.random.default_rng(7)
    n = 1_000_000
    a = np.round(np.exp(rng.uniform(0, np.log(5e5), n))).astype(np.float32)
    lam = np.maximum(a + rng.uniform(-9, 9, n) * np.sqrt(a), 1e-3).astype(np.float32)
    p = gammainc(a.astype(float), lam.astype(float))
    v = np.clip(p + rng.normal(0, 1e-3, n), 0, 1 - 1e-9)
    u = ((np.floor(v * 2**23) + 0.5) * 2.0**-23).astype(np.float32)
    assert np.array_equal(M.developable_gpu(a, lam, u), M.developable_gpu(a, lam, u, exact=True))


def test_peizer_pratt_error_within_margin():
    rng = np.random.default_rng(8)
    a = np.round(np.exp(rng.uniform(np.log(5), np.log(1e6), 1_000_000))).astype(np.float32)
    lam = np.maximum(a + rng.uniform(-8, 8, a.size) * np.sqrt(a), 1e-3).astype(np.float32)
    err = np.abs(M.pp_tail_gpu(a, lam) - gammainc(a.astype(float), lam.astype(float)))
    assert err.max() < 3e-4 / 4  # PP_MARGIN with a safety factor


@pytest.mark.parametrize("net_d", [0.3, 1.0, 1.6])
def test_preview_covariance_matches_full_render(stock, net_d):
    """The preview's lattice-pixel covariance formula agrees with the exact renderer."""
    from filmsim import preview

    p, L, n = 4.46, 23, 512
    le = model.log_exposure_for_net_density(net_d, stock, 6.5)
    T0, cov = preview.pixel_covariance(le, stock, 6.5, p, L)
    v = []
    for seed in range(4):
        T = M.render(10.0**le, stock, 6.5, p, shape=(n, n), seed=seed, sampling="lattice",
                     lattice=L).grain_transmittance.astype(float)
        c = T - T.mean()
        v.append([T.mean(), c.var(), 0.5 * (np.mean(c[:, 1:] * c[:, :-1]) + np.mean(c[1:] * c[:-1]))])
    m = np.mean(v, axis=0)
    assert m[0] == pytest.approx(T0, rel=2e-3)
    assert m[1] == pytest.approx(cov[1, 1], rel=0.01)  # measured: within 0.2%
    assert m[2] == pytest.approx(cov[1, 2], abs=0.1 * cov[1, 2] + 4 * m[1] / (n * 2))


# --------------------------------------------------------------------------- colour (Step 12)


@pytest.fixture(scope="module")
def colour_stock():
    from filmsim import fit_colour
    from filmsim.datasheet import DATA_DIR

    return fit_colour.from_json(DATA_DIR / "vision3_5219/stock_fit.json")


@pytest.mark.parametrize("j", [0, 1, 2])
def test_colour_layer_matches_reference(colour_stock, j):
    """Coverage sublayers and fog grains: the GPU kernel reproduces the reference."""
    from filmsim import render_colour

    layer = colour_stock.layers[j]
    for le in (-3.0, -1.6, 0.3):
        a = R.render(10**le, layer, colour_stock.time_min, 2.0, shape=(40, 40), sampling="lattice", lattice=10,
                     seed=render_colour.layer_seed(11, j))
        b = M.render(10**le, layer, colour_stock.time_min, 2.0, shape=(40, 40), lattice=10,
                     seed=render_colour.layer_seed(11, j))
        diff = np.abs(a.grain_transmittance - b.grain_transmittance)
        assert np.mean(diff > 1e-5) < 2e-3  # rare float32 boundary cases (one sample point)
        assert diff.max() < 0.02


def test_colour_render_bands_and_crops_join(colour_stock):
    from filmsim import render_colour

    rng = np.random.default_rng(0)
    H = 10 ** rng.uniform(-3, 0, (90, 80, 3))
    full = render_colour.render(H, colour_stock, 3.0, seed=4, band_rows=32).dye_amounts
    m = max(R.exposure_margin_px(layer, colour_stock.time_min, 3.0) for layer in colour_stock.layers)
    crop = render_colour.render(H[30 - m:60 + m, 30 - m:60 + m], colour_stock, 3.0, shape=(30, 30),
                                origin_px=(30, 30), exposure_offset=(m, m), seed=4).dye_amounts
    np.testing.assert_array_equal(crop, full[30:60, 30:60])


def test_colour_pipeline_grain_crop_matches_full_frame(tmp_path):
    """Step 14: with rendered grain, a crop through the colour pipeline equals the same
    region of the full frame (strips carry real neighbours for effects and crystals)."""
    import tifffile

    from filmsim import layers, pipeline_colour as pc, rawfile

    rng = np.random.default_rng(11)
    a = 0.05 + 0.4 * rng.random((40, 48, 3))
    up, _ = layers.exposure_table(5500.0)
    img = rawfile.LinearImage(np.round(a * 65535).astype(np.uint16), 65535.0, np.diag(up.xyz_from_rgb @ np.ones(3)),
                              neutral_cct_k=5500.0)
    kw = dict(grain=True, film_long_edge_mm=0.6, strip_rows=16, log=lambda *x: None)
    pc.develop(img, tmp_path / "full.tif", **kw)
    pc.develop(img, tmp_path / "crop.tif", crop=(10, 9, 24, 20), **kw)
    full = tifffile.imread(tmp_path / "full.tif").astype(int)
    crop = tifffile.imread(tmp_path / "crop.tif").astype(int)
    assert np.abs(full[9:29, 10:34] - crop).max() <= 1
    assert full.std() > 0


@pytest.mark.parametrize("le", [-3.0, -1.6, 0.0])
def test_colour_preview_matches_mlx_grain(colour_stock, le):
    """Step 15: per layer, the statistical preview (box pixels) has the pixel variance and
    48 µm granularity of MLX renders at a resolving lattice (2 µm/px, L = 30: 0.067 µm)."""
    from filmsim import preview, render_colour

    p, n = 2.0, 384
    kw = dict(shape=(n, n), seed=900)
    mlx = render_colour.render(np.full(3, 10.0**le), colour_stock, p, lattice=30, **kw)
    pre = render_colour.render(np.full(3, 10.0**le), colour_stock, p, backend="preview", lattice=None, **kw)
    for k, layer in enumerate(colour_stock.layers):
        a = mlx.layer_transmittance[..., k].astype(float)
        b = pre.layer_transmittance[..., k].astype(float)
        assert b.var() / b.mean() ** 2 == pytest.approx(a.var() / a.mean() ** 2, rel=0.06)
        ga = measure.aperture_granularity(a, p)
        gb = measure.aperture_granularity(b, p)
        want = model.rms_granularity_at(le, layer, colour_stock.time_min)
        for g in (ga, gb):
            assert g.sigma_d == pytest.approx(want, abs=4 * g.stderr + 0.015 * want)
