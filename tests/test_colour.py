"""Step 11 checkpoint: the colour tone model of VISION3 500T 5219, with Status M from dye spectra."""

import json

import numpy as np
import pytest

from filmsim import colour, densitometry, fit_colour
from filmsim.datasheet import DATA_DIR, load_csv, source_notes

FIT_JSON = DATA_DIR / "vision3_5219/tone_fit.json"
TARGET = 0.05  # PLAN.md Step 11 provisional target


@pytest.fixture(scope="module")
def stock():
    return fit_colour.from_json(FIT_JSON)


def curves():
    c = load_csv("vision3_5219/characteristic_curves.csv")
    return {k: (c["log_exposure_lux_s"][c["layer"] == k].astype(float), c["density"][c["layer"] == k].astype(float))
            for k in colour.LAYERS}


# ----------------------------------------------------------------- Status M


def test_status_m_source():
    notes = " ".join(source_notes(densitometry.STATUS_M_CSV))
    assert "ISO 5-3" in notes and "Table 4" in notes and "law.resource.org" in notes


def test_status_m_products_peak_where_the_table_does():
    wl = np.arange(380.0, 801.0)
    p = densitometry.status_m_products(wl)
    assert [wl[i] for i in p.argmax(axis=1)] == [450.0, 540.0, 640.0]
    np.testing.assert_allclose(p.max(axis=1), 1.0)
    # extrapolation beyond the table: B at 400 nm is 2.103 - 10 x 0.250 in log10
    assert densitometry.status_m_products([400.0])[0, 0] == pytest.approx(10 ** (2.103 - 2.5 - 5))


def test_status_m_of_a_neutral_density_is_that_density():
    wl = colour.WL
    np.testing.assert_allclose(densitometry.status_m(np.full(wl.shape, 0.7), wl), 0.7, rtol=1e-12)
    np.testing.assert_allclose(densitometry.status_m(np.zeros(wl.shape), wl), 0.0, atol=1e-12)


def test_datasheet_midscale_neutral_is_a_grey_on_the_curves():
    """An independent check of the data (and of Status M): the midscale neutral's Status M
    densities fall on all three characteristic curves at the same exposure."""
    d = densitometry.status_m(colour.dye_curve("midscale_neutral"), colour.WL)
    c = curves()
    le = [np.interp(d[j], c[k][1], c[k][0]) for j, k in enumerate(colour.LAYERS)]
    assert np.ptp(le) < 0.05


# ----------------------------------------------------------------- the model


def test_no_dye_gives_d_min(stock):
    np.testing.assert_allclose(colour.spectral_density(np.zeros(3)), colour.dmin_spectrum())


def test_dye_amount_shapes(stock):
    assert stock.dye_amounts(np.full(3, -1.0)).shape == (3,)
    assert stock.dye_amounts(np.zeros((5, 4, 3))).shape == (5, 4, 3)
    assert colour.neutral_status_m(np.linspace(-3, 0, 7), stock).shape == (7, 3)


def test_each_layer_only_moves_with_its_own_exposure(stock):
    a = stock.dye_amounts(np.array([-1.0, -2.0, -3.0]))
    b = stock.dye_amounts(np.array([-1.0, -2.0, 0.0]))
    assert a[0] == b[0] and a[1] == b[1] and b[2] > a[2]


# ----------------------------------------------------------------- the fit (checkpoint)


@pytest.mark.parametrize("j,ch", list(enumerate(colour.LAYERS)))
def test_fit_within_target(stock, j, ch):
    le, d = curves()[ch]
    err = colour.neutral_status_m(le, stock, 64)[:, j] - d
    assert np.max(np.abs(err)) <= TARGET


def test_midscale_neutral_spectrum_matches(stock):
    m = colour.midscale_check(stock)
    assert m["rms_error"] < 0.03
    assert m["max_abs_error"] < 0.08
    np.testing.assert_allclose(m["dye_amounts"], m["best_dye_amounts"], atol=0.03)


def test_d_min_matches_the_curves(stock):
    c = curves()
    d = colour.neutral_status_m(float(c["B"][0][0]), stock, 64)
    np.testing.assert_allclose(d, [c[k][1][0] for k in colour.LAYERS], atol=0.01)


def test_fitted_parameters_are_physical(stock):
    for s in stock.layers:
        assert s.developments[0].base_fog_density >= 0  # fog dye
        assert s.developments[0].developed_radius_ratio >= 1  # dye cloud at least the crystal size
        assert all(p.density > 0 and 0 < p.quantum_efficiency <= 1 for p in s.populations)
    # every layer's ceiling lies above its dye amount at the graph's last point
    assert np.all(stock.max_dye_amounts() > stock.dye_amounts(np.full(3, 1.0)))


def test_json_records_its_source():
    doc = json.loads(FIT_JSON.read_text())
    assert "H-1-5219" in doc["source"] and "ISO 5-3" in doc["source"]
    assert doc["fitted_to"] == "vision3_5219/characteristic_curves.csv"
    assert "3200 K-equivalent" in doc["log_exposure_units"]


def test_refit_reproduces_stored_parameters():
    """Guards against the code and tone_fit.json drifting apart (~16 s)."""
    doc = json.loads(FIT_JSON.read_text())
    res = fit_colour.fit()
    assert list(doc["parameter_vector"]) == fit_colour.parameter_names(res.config)
    np.testing.assert_allclose(res.x, list(doc["parameter_vector"].values()), atol=1e-3)
