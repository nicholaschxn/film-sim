"""Tests for hashed grain generation and the NumPy reference renderer (Step 3)."""

import numpy as np
import pytest
from scipy.special import gammainc

from filmsim import fit, grains as G, model, render_ref as R
from filmsim.datasheet import DATA_DIR


@pytest.fixture(scope="module")
def stock():
    return fit.from_json(DATA_DIR / "double_x_5222/tone_fit.json")


# ------------------------------------------------------------------ hashing / variates


def test_uniforms_are_in_open_interval_and_float32_exact():
    u = G.uniform(3, 1, np.arange(200_000))
    assert u.min() > 0 and u.max() < 1
    assert np.array_equal(u.astype(np.float32).astype(np.float64), u)
    assert abs(u.mean() - 0.5) < 4 * np.sqrt(1 / 12 / u.size)


def test_hash_handles_negative_keys_like_uint32_wraparound():
    assert G.hash32(-1, 7) == G.hash32(2**32 - 1, 7)
    assert G.hash32(1, 2) != G.hash32(2, 1)


def test_normals_and_poisson():
    z0, z1 = G.normal_pair(5, np.arange(300_000), stream_a=1, stream_b=2)
    assert abs(z0.mean()) < 0.01 and abs(z0.std() - 1) < 0.01 and abs(np.corrcoef(z0, z1)[0, 1]) < 0.01
    assert np.abs(z0).max() <= G.Z_CLIP
    k = G.poisson_inverse(G.uniform(9, np.arange(300_000)), 12.5)
    assert abs(k.mean() - 12.5) < 0.05 and abs(k.var() - 12.5) < 0.2


def test_generated_crystals_follow_population_parameters():
    c = G.generate_cells(0, 1, 8.0, 0.25, 0.3, 2.0, -50, 20, 120, 120)
    n = c.count.sum()
    assert abs(n / (120 * 2.0) ** 2 - 8.0) < 4 * np.sqrt(8.0 / (120 * 2.0) ** 2)
    lr = np.log(c.radius_um[c.valid])
    assert abs(lr.mean() - np.log(0.25)) < 0.003 and abs(lr.std() - 0.3) < 0.003
    fx = c.x_um[c.valid] / 2.0 - np.floor(c.x_um[c.valid] / 2.0)
    assert abs(fx.mean() - 0.5) < 0.005  # uniform within the cell
    # cells are independent of the block they are generated in
    d = G.generate_cells(0, 1, 8.0, 0.25, 0.3, 2.0, -40, 30, 5, 5)
    sub = (slice(10, 15), slice(10, 15))
    assert np.array_equal(d.count, c.count[sub])
    m = d.valid
    assert np.array_equal(d.x_um[m], c.x_um[sub][:, :, : d.x_um.shape[-1]][m])


# ------------------------------------------------------------------ renderer


def test_same_seed_identical_different_seed_differs(stock):
    a = R.render(0.02, stock, 6.5, 1.0, shape=(40, 40), seed=4, n_samples=8)
    b = R.render(0.02, stock, 6.5, 1.0, shape=(40, 40), seed=4, n_samples=8)
    c = R.render(0.02, stock, 6.5, 1.0, shape=(40, 40), seed=5, n_samples=8)
    assert np.array_equal(a.transmittance, b.transmittance)
    assert not np.array_equal(a.transmittance, c.transmittance)


def test_adjacent_crops_tile_seamlessly(stock):
    whole = R.render(0.03, stock, 6.5, 0.7, shape=(30, 50), seed=2, n_samples=8)
    left = R.render(0.03, stock, 6.5, 0.7, shape=(30, 20), origin_px=(0, 0), seed=2, n_samples=8)
    right = R.render(0.03, stock, 6.5, 0.7, shape=(30, 30), origin_px=(0, 20), seed=2, n_samples=8)
    assert np.array_equal(whole.transmittance, np.hstack([left.transmittance, right.transmittance]))


def test_crops_of_nonuniform_exposure_join_with_margin(stock):
    """Crystals near a crop edge are exposed by interpolation into the margin, so a crop of
    an exposure map equals the same region of the whole render."""
    pix, t = 0.7, 6.5
    yy, xx = np.indices((30, 50))
    H = 10 ** (-2.2 + 0.4 * np.sin(xx / 1.3) + 0.4 * np.cos(yy / 1.1))  # varies pixel to pixel
    whole = R.render(H, stock, t, pix, seed=2, n_samples=8)
    m = R.exposure_margin_px(stock, t, pix, "gaussian")
    y0, x0, h, w = 9, 17, 12, 20
    sub = H[y0 - m:y0 + h + m, x0 - m:x0 + w + m]
    crop = R.render(sub, stock, t, pix, origin_px=(y0, x0), exposure_offset=(m, m), seed=2, n_samples=8)
    assert crop.transmittance.shape == (h, w)
    assert np.array_equal(crop.transmittance, whole.transmittance[y0:y0 + h, x0:x0 + w])
    # without the margin, crystals at the crop edge see clamped exposure
    bare = R.render(H[y0:y0 + h, x0:x0 + w], stock, t, pix, origin_px=(y0, x0), seed=2, n_samples=8)
    assert not np.array_equal(bare.transmittance, whole.transmittance[y0:y0 + h, x0:x0 + w])


def test_zero_exposure_gives_base_plus_fog(stock):
    r = R.render(0.0, stock, 6.5, 2.0, shape=(16, 16), n_samples=4)
    assert np.allclose(r.density, stock.development(6.5).base_fog_density)


def test_coverage_matches_brute_force(stock):
    """Neighbour-cell search vs. testing every developed disc against every point."""
    t, pix, shape, seed, H = 9.0, 0.2, (24, 24), 3, 0.05
    r = R.render(H, stock, t, pix, shape=shape, seed=seed, n_samples=1, filter_sigma_px=0.0)
    dev = stock.development(t)
    py, px = (np.indices(shape) + 0.5) * pix
    covered = np.zeros(shape, bool)
    for p, (pop, k_med) in enumerate(zip(stock.populations, dev.threshold_median)):
        cell = R.CELL_FACTOR * G.max_radius(pop.radius_median, pop.radius_sigma)
        n = int(np.ceil(shape[0] * pix / cell)) + 4
        c = G.generate_cells(seed, p, pop.density, pop.radius_median, pop.radius_sigma, cell, -2, -2, n, n)
        lam = pop.quantum_efficiency * stock.photons_per_um2_per_lux_s * np.pi * c.radius_um**2 * H
        k = k_med * np.exp(pop.threshold_sigma * c.z_threshold)
        d = c.valid & (c.u_photon < gammainc(np.ceil(k), lam))
        gx, gy, gr = c.x_um[d], c.y_um[d], dev.developed_radius_ratio * c.radius_um[d]
        d2 = (px[..., None] - gx) ** 2 + (py[..., None] - gy) ** 2
        covered |= np.any(d2 <= gr**2, axis=-1)
    assert covered.any() and not covered.all()
    assert np.array_equal(r.grain_transmittance, (~covered).astype(float))


def test_large_pixel_mean_density_near_model(stock):
    """Loose sanity check; the real agreement test is Step 4."""
    for log_h in (-2.3, -1.0):
        r = R.render(10**log_h, stock, 6.5, 6.0, shape=(48, 48), seed=1, n_samples=16)
        d_model = float(model.density(np.array([log_h]), stock, 6.5)[0])
        assert -np.log10(r.transmittance.mean()) == pytest.approx(d_model, abs=0.02)


def test_exposure_map_is_followed(stock):
    H = np.full((32, 64), 10**-2.5)
    H[:, 32:] = 10**-1.0
    r = R.render(H, stock, 6.5, 2.0, n_samples=8, seed=1)
    assert r.density[:, 40:].mean() > r.density[:, :24].mean() + 0.5


# ------------------------------------------------------------------ lattice sampling (Step 5)


def test_lattice_offsets_are_a_regular_grid():
    oy, ox = R.lattice_offsets(4)
    assert np.allclose(np.unique(ox), [0.125, 0.375, 0.625, 0.875])
    assert oy.size == 16


def test_lattice_mode_mean_density_near_model(stock):
    for log_h in (-2.3, -1.0):
        r = R.render(10**log_h, stock, 6.5, 6.0, shape=(32, 32), seed=1, sampling="lattice", lattice=12)
        d_model = float(model.density(np.array([log_h]), stock, 6.5)[0])
        assert -np.log10(r.transmittance.mean()) == pytest.approx(d_model, abs=0.02)


def test_lattice_crops_tile_seamlessly(stock):
    kw = dict(seed=2, sampling="lattice", lattice=6)
    whole = R.render(0.03, stock, 6.5, 3.0, shape=(20, 30), **kw)
    top = R.render(0.03, stock, 6.5, 3.0, shape=(8, 30), origin_px=(0, 0), **kw)
    bottom = R.render(0.03, stock, 6.5, 3.0, shape=(12, 30), origin_px=(8, 0), **kw)
    assert np.array_equal(whole.transmittance, np.vstack([top.transmittance, bottom.transmittance]))
