"""Step 2 checkpoint: the fitted tone model matches all five datasheet curves."""

import json

import numpy as np
import pytest

from filmsim import fit, model
from filmsim.datasheet import DATA_DIR, load_csv

FIT_JSON = DATA_DIR / "double_x_5222/tone_fit.json"
TARGET = 0.05  # PLAN.md Step 2 provisional target


@pytest.fixture(scope="module")
def stock():
    return fit.from_json(FIT_JSON)


@pytest.mark.parametrize("t", [4.0, 5.0, 6.5, 9.0, 12.0])
def test_fit_within_target(stock, t):
    c = load_csv("double_x_5222/characteristic_curves.csv")
    m = c["dev_time_min"] == t
    err = model.density(c["log_exposure_lux_s"][m], stock, t, 64) - c["density"][m]
    assert np.max(np.abs(err)) <= TARGET


def test_fitted_parameters_are_physical(stock):
    devs = sorted(stock.developments, key=lambda d: d.time_min)
    assert all(d.developed_radius_ratio >= 1.0 for d in devs)  # silver larger than crystal
    g = [d.developed_radius_ratio for d in devs]
    fog = [d.base_fog_density for d in devs]
    assert np.all(np.diff(g) > 0)  # more development -> more silver per grain
    assert np.all(np.diff(fog) >= 0)  # fog rises with development time
    for p in stock.populations:
        assert 0 < p.quantum_efficiency <= 1 and p.density > 0


def test_json_records_its_source():
    doc = json.loads(FIT_JSON.read_text())
    assert "H-1-5222" in doc["source"]
    assert doc["fitted_to"] == "double_x_5222/characteristic_curves.csv"


def test_refit_reproduces_stored_parameters():
    """Guards against the code and tone_fit.json drifting apart (~15 s)."""
    doc = json.loads(FIT_JSON.read_text())
    res = fit.fit(fit.FitConfig())
    stored = np.array(list(doc["parameter_vector"].values()))
    assert list(doc["parameter_vector"]) == fit.parameter_names(res.config)
    assert np.allclose(res.x, stored, atol=1e-3)
