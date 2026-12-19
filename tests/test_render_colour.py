"""Step 12: three-layer colour rendering (NumPy reference; the GPU tests are in test_render_mlx.py)."""

import numpy as np
import pytest

from filmsim import colour, fit_colour, measure, model, render_colour, render_ref
from filmsim.datasheet import DATA_DIR

STOCK_JSON = DATA_DIR / "vision3_5219/stock_fit.json"


@pytest.fixture(scope="module")
def stock():
    return fit_colour.from_json(STOCK_JSON)


def test_layer_seeds_are_deterministic_and_distinct():
    s = [render_colour.layer_seed(7, k) for k in range(3)]
    assert s == [render_colour.layer_seed(7, k) for k in range(3)]
    assert len(set(s + [render_colour.layer_seed(8, k) for k in range(3)])) == 6


def test_fog_rescaling_keeps_the_uniform_uniform():
    u = (np.arange(100000) + 0.5) / 100000
    v = render_ref.fog_rescaled(u, 0.1)
    assert np.mean(v < 0) == pytest.approx(0.1, abs=1e-4)  # fog crystals
    w = v[v >= 0]
    assert w.min() >= 0 and w.max() <= 1
    assert np.histogram(w, bins=10, range=(0, 1))[0] == pytest.approx(9000, abs=2)
    np.testing.assert_array_equal(render_ref.fog_rescaled(u, 0.0), u)


@pytest.mark.parametrize("j", [0, 1, 2])
def test_reference_layer_matches_the_model(stock, j):
    """CI-sized version of the Step 12 wedge: rendered macro density within 4 standard errors."""
    layer = stock.layers[j]
    for i, le in enumerate((-3.0, -1.6, 0.0)):
        r = render_ref.render(10**le, layer, stock.time_min, 4.0, shape=(48, 48), sampling="lattice", lattice=8,
                              seed=render_colour.layer_seed(900 + i, j))
        m = measure.patch_density(r.transmittance)
        expected = float(model.density(np.array([le]), layer, stock.time_min, 64)[0])
        assert abs(m.density - expected) < 4 * m.stderr, (j, le, m.density, expected, m.stderr)


def test_unexposed_film_has_no_dye_above_d_min(stock):
    r = render_colour.render(np.full(3, 1e-9), stock, 4.0, shape=(48, 48), backend="ref", sampling="lattice",
                             lattice=6, seed=3)
    for k in range(3):
        m = measure.patch_density(r.layer_transmittance[..., k])
        assert abs(m.density - (stock.layers[k].developments[0].base_fog_density
                                + stock.fog_grain_amounts()[k])) < 4 * m.stderr + 1e-6


def test_status_m_per_pixel_matches_the_patch_model(stock):
    r = render_colour.render(np.full(3, 10**-1.6), stock, 4.0, shape=(48, 48), backend="ref", sampling="lattice",
                             lattice=6, seed=5)
    patch = -np.log10(np.mean(10.0 ** -r.status_m(), axis=(0, 1)))
    np.testing.assert_allclose(patch, colour.neutral_status_m(-1.6, stock, 64), atol=0.03)


def test_resolving_lattice_is_half_the_smallest_cloud_radius(stock):
    r = min(layer.development(stock.time_min).developed_radius_ratio * pop.radius_median
            for layer in stock.layers for pop in layer.populations)
    assert render_colour.resolving_lattice_um(stock) == pytest.approx(0.5 * r)
    assert render_colour.resolving_lattice_um(stock) < 0.1  # the 0.2 µm default would not resolve 5219
