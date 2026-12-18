"""Tests for the analytic grain model (filmsim/model.py) and unit conversions."""

import numpy as np
import pytest
from scipy.stats import poisson
from scipy.special import ndtr

from filmsim import model, units


def brute_p_dev(lam, k_med, k_sigma):
    n = np.arange(0, int(lam + 30 * np.sqrt(lam) + 60))
    cdf_k = np.where(n >= 1, ndtr((np.log(np.maximum(n, 1)) - np.log(k_med)) / k_sigma), 0.0)
    return float(np.sum(poisson.pmf(n, lam) * cdf_k))


@pytest.mark.parametrize("lam", [1e-3, 0.3, 2.0, 17.0, 140.0, 900.0])
@pytest.mark.parametrize("k_med,k_sigma", [(1.0, 0.05), (4.0, 0.5), (20.0, 1.5), (75.0, 1.85)])
def test_p_developable_matches_poisson_sum(lam, k_med, k_sigma):
    assert model.p_developable(lam, k_med, k_sigma) == pytest.approx(brute_p_dev(lam, k_med, k_sigma),
                                                                     rel=1e-4, abs=1e-9)


@pytest.mark.parametrize("k_sigma", [0.3, 1.0, 2.0])
def test_large_lambda_branch_is_continuous(k_sigma):
    below = model.p_developable(model.LAM_EXACT * (1 - 1e-9), 900.0, k_sigma)
    above = model.p_developable(model.LAM_EXACT, 900.0, k_sigma)
    assert above == pytest.approx(below, abs=2e-5)


def test_fixed_threshold_of_one_photon_is_one_minus_exp():
    lam = np.array([0.01, 0.5, 3.0])
    p = model.p_developable(lam, 0.9, 1e-4)  # every k in (0, 1] -> any absorbed photon develops
    assert np.allclose(p, 1 - np.exp(-lam), rtol=1e-4)


def _stock(opacity=1.0, rho=5.0):
    pop = model.GrainPopulation(rho, 0.4, 0.3, 0.3, 1.0)
    return model.Stock((pop,), (model.Development(6.5, (20.0,), 1.3, 0.2, opacity),))


def test_density_is_monotonic_and_reaches_boolean_ceiling():
    st = _stock()
    x = np.linspace(-5, 5, 400)
    d = model.density(x, st, 6.5)
    assert np.all(np.diff(d) >= -1e-12)
    assert d[0] == pytest.approx(0.2, abs=1e-4)  # base + fog only
    assert d[-1] == pytest.approx(model.max_density(st, 6.5), rel=1e-3)


def test_net_density_is_linear_in_opacity_and_crystal_density():
    x = np.linspace(-3, 0, 7)
    base = model.net_density(x, _stock(), 6.5)
    assert np.allclose(model.net_density(x, _stock(opacity=0.5), 6.5), 0.5 * base)
    assert np.allclose(model.net_density(x, _stock(rho=10.0), 6.5), 2.0 * base)


def test_quadrature_is_converged():
    x = np.linspace(-3, 0, 31)
    st = _stock()
    assert np.allclose(model.density(x, st, 6.5, n_quad=32), model.density(x, st, 6.5, n_quad=96), atol=2e-4)


def test_photons_per_lux_second():
    # ~1.1e4 photons/µm²/lux-s for daylight (400-700 nm) is the commonly quoted figure
    assert 1.0e4 < units.PHOTONS_PER_UM2_PER_LUX_S_DAYLIGHT < 1.2e4
    # a narrow band at the V(λ) peak: 1 lux-s of 555 nm light carries 1/683 J/m²
    narrow = units.photons_per_um2_per_lux_s(5500.0, band_nm=(554.0, 556.0))
    assert narrow > 0


# --------------------------------------------------------------------------- granularity (Step 7)


def test_covariance_at_zero_is_bernoulli_variance():
    from filmsim import fit, pipeline

    stock = fit.from_json(pipeline.TONE_FIT_JSON)
    le = -1.3
    T = 10 ** -model.net_density(np.array([le]), stock, 6.5)[0]
    c0 = model.transmittance_covariance(np.array([0.0, 50.0]), le, stock, 6.5)
    assert c0[0] == pytest.approx(T * (1 - T), rel=1e-9)  # a point is either covered or not
    assert c0[1] == 0.0  # beyond twice the largest grain


def test_disc_overlap_area():
    assert model.disc_overlap_area(0.0, 2.0) == pytest.approx(np.pi * 4)
    assert model.disc_overlap_area(4.0, 2.0) == 0.0
    assert model.disc_overlap_area(2.0, 1.0) == 0.0


def test_fitted_stock_reproduces_kodak_granularity():
    """Crystal-size scale calibrated to H-1-5222's diffuse rms granularity 14 (Step 7)."""
    from filmsim import fit, pipeline

    stock = fit.from_json(pipeline.TONE_FIT_JSON)
    g = 1000 * model.rms_granularity(stock, 6.5)
    assert g == pytest.approx(pipeline.datasheet_value("diffuse_rms_granularity"), rel=0.01)
