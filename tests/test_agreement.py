"""Step 4 checkpoint: rendered step-wedge densities match the analytic model.

A smaller version of scripts/step_wedge_5222.py, sized for CI: 11 steps at the
reference development time (the script does 21 steps at all five times). Seeds are
fixed, so the result is deterministic.
"""

import dataclasses

import numpy as np
import pytest
from scipy.stats import chi2

from filmsim import fit, measure, model, render_ref
from filmsim.datasheet import DATA_DIR

TIME = 6.5
STEPS = np.round(np.arange(-3.0, 0.0 + 1e-9, 0.3), 2)


@pytest.fixture(scope="module")
def stock():
    return fit.from_json(DATA_DIR / "double_x_5222/tone_fit.json")


@pytest.fixture(scope="module")
def wedge(stock):
    out = []
    for i, lh in enumerate(STEPS):
        r = render_ref.render(10**lh, stock, TIME, 6.0, shape=(96, 96), seed=7000 + i, n_samples=8)
        out.append(measure.patch_density(r.transmittance))
    return out


def _chi2(wedge, predict):
    z = np.array([(m.density - predict(lh)) / m.stderr for lh, m in zip(STEPS, wedge)])
    return z, float(np.sum(z**2))


def test_wedge_matches_model_within_monte_carlo_noise(stock, wedge):
    z, c2 = _chi2(wedge, lambda lh: float(model.density(np.array([lh]), stock, TIME, 64)[0]))
    assert np.max(np.abs(z)) < 4.0
    assert chi2.sf(c2, len(STEPS)) > 1e-3


def test_wedge_rejects_a_slightly_wrong_model(stock, wedge):
    """The comparison must be sensitive: 3% higher thresholds should fail decisively."""
    devs = tuple(dataclasses.replace(d, threshold_median=tuple(1.03 * k for k in d.threshold_median))
                 for d in stock.developments)
    wrong = dataclasses.replace(stock, developments=devs)
    _, c2 = _chi2(wedge, lambda lh: float(model.density(np.array([lh]), wrong, TIME, 64)[0]))
    assert chi2.sf(c2, len(STEPS)) < 1e-6


def test_patch_density_stderr_from_blocks():
    rng = np.random.default_rng(0)
    T = rng.uniform(0.2, 0.4, size=(64, 64))  # iid pixels: block SE ~ pixel std / sqrt(N)
    m = measure.patch_density(T, 8)
    assert m.stderr_transmittance == pytest.approx(T.std() / np.sqrt(T.size), rel=0.3)
    assert m.density == pytest.approx(-np.log10(T.mean()))
