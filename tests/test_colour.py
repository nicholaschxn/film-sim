"""Steps 11-12 checkpoints: the VISION3 500T 5219 colour stock (tone, Status M from dye spectra, grain)."""

import json

import numpy as np
import pytest

from filmsim import colour, densitometry, fit_colour
from filmsim.datasheet import DATA_DIR, load_csv, source_notes

FIT_JSON = DATA_DIR / "vision3_5219/stock_fit.json"
TARGET = 0.05  # PLAN.md Step 11 provisional target
GRAIN_TARGET = 0.10  # PLAN.md Step 12: granularity within ~10%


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
        dev = s.developments[0]
        assert dev.base_fog_density >= 0  # fog dye
        assert dev.developed_radius_ratio >= 1  # dye cloud at least the crystal size
        assert all(p.density > 0 and 0 < p.quantum_efficiency <= 1 for p in s.populations)
        assert all(0 <= f <= 0.3 for f in dev.fog_fraction)
        assert all(d > 0 for d in dev.coverage_density)
        assert s.populations[0].radius_median > s.populations[1].radius_median  # fast sublayer: larger clouds
    # every layer's ceiling lies above its dye amount at the graph's last point
    assert np.all(stock.max_dye_amounts() > stock.dye_amounts(np.full(3, 1.0)))


def test_json_records_its_source():
    doc = json.loads(FIT_JSON.read_text())
    assert "H-1-5219" in doc["source"] and "ISO 5-3" in doc["source"]
    assert doc["fitted_to"] == ["vision3_5219/characteristic_curves.csv", "vision3_5219/rms_granularity.csv"]
    assert "3200 K-equivalent" in doc["log_exposure_units"]


def test_parameter_vector_reproduces_the_stored_stock(stock):
    """Guards against the code and stock_fit.json drifting apart. (A full refit,
    ``scripts/fit_stock_colour.py``, takes about an hour.) Compared to 1e-12 relative,
    because exp() may differ in the last bit between platforms."""
    import dataclasses

    doc = json.loads(FIT_JSON.read_text())
    cfg = fit_colour.ColourFitConfig()
    assert list(doc["parameter_vector"]) == fit_colour.parameter_names(cfg)
    rebuilt = fit_colour.unpack(np.array(list(doc["parameter_vector"].values())), cfg)

    def leaves(x):
        if dataclasses.is_dataclass(x):
            return [v for f in dataclasses.fields(x) if f.compare for v in leaves(getattr(x, f.name))]
        if isinstance(x, (tuple, list)):
            return [v for e in x for v in leaves(e)]
        return [x]

    a, b = leaves(rebuilt), leaves(stock)
    assert len(a) == len(b)
    for u, v in zip(a, b):
        if isinstance(u, float) or isinstance(v, float):
            assert u == pytest.approx(v, rel=1e-12, abs=1e-300)
        else:
            assert u == v


def test_granularity_within_target(stock):
    """Status M granularity against Kodak's curves (48 µm aperture)."""
    cfg = fit_colour.ColourFitConfig()
    le, kodak = fit_colour.load_grain(cfg)
    g = fit_colour.predict_grain(stock, le, cfg)
    for j, ch in enumerate(colour.LAYERS):
        rel = g[:, j] / kodak[ch] - 1.0
        assert np.sqrt(np.mean(rel**2)) < GRAIN_TARGET, ch
        assert np.max(np.abs(rel)) < 2 * GRAIN_TARGET, ch


def test_granularity_offset_aligns_the_density_curves():
    """Kodak's granularity axis is relative; one offset places it on log E for all channels."""
    assert fit_colour.grain_offset(fit_colour.ColourFitConfig()) == pytest.approx(-3.84, abs=0.03)


def test_channel_granularity_is_the_jacobian_form_for_thin_dye(stock):
    """With faint dye clouds the exact point-level form reduces to linearised Status M."""
    import dataclasses

    def thin(layer):
        dev = layer.developments[0]
        return dataclasses.replace(layer, developments=(dataclasses.replace(
            dev, coverage_density=tuple(0.01 * c for c in dev.coverage_density)),))

    st = dataclasses.replace(stock, layers=tuple(thin(s) for s in stock.layers))
    for le in (-2.3, -0.8):
        lin = colour.channel_granularity_linear(le, st)
        np.testing.assert_allclose(colour.channel_granularity(le, st, n_d=401, step_nm=2.0), lin, rtol=0.01)


def test_channel_granularity_is_below_the_jacobian_form_for_dense_dye(stock):
    """Dense clouds: a covered point is no small perturbation, and the linearisation
    overstates the grain at high density (Step 12)."""
    lin = colour.channel_granularity_linear(0.0, stock)
    assert np.all(colour.channel_granularity(0.0, stock) < 0.97 * lin)
