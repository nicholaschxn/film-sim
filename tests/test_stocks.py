"""Colour negative stock registry and the per-stock reference light (5219 tungsten, 5207 daylight)."""

import numpy as np
import pytest

from filmsim import colour, datasheet, layers, print_2383 as p23, stocks, units

WL = layers.WL
TUNGSTEN = units.blackbody(WL, 3200.0)
DAYLIGHT = units.blackbody(WL, 5500.0)


def test_registry():
    assert stocks.get("5219").reference_cct == 3200.0 and stocks.get("5219").ei == 500.0
    assert stocks.get("5207").reference_cct == 5500.0 and stocks.get("5207").ei == 250.0
    assert stocks.get("5207").check_ei == 64.0 and stocks.get("5207").check_filter == "80A"
    with pytest.raises(KeyError):
        stocks.get("5203")


def test_every_stock_has_its_data():
    for code, st in stocks.NEGATIVES.items():
        for name in ("characteristic_curves", "rms_granularity", "mtf", "spectral_sensitivity",
                     "spectral_dye_density", "datasheet_values"):
            notes = " ".join(datasheet.source_notes(st.data_dir / f"{name}.csv"))
            assert f"H-1-{code}" in notes, (code, name)


def test_reference_light_is_unit_speed():
    np.testing.assert_allclose(layers.relative_speed(TUNGSTEN, film="5219"), 1.0, rtol=1e-12)
    np.testing.assert_allclose(layers.relative_speed(DAYLIGHT, film="5207"), 1.0, rtol=1e-12)


def test_5207_tungsten_rating_behind_80a():
    """Step 10's checkpoint for 250D: EI 250 in daylight predicts Kodak's EI 64 for 3200 K
    behind an 80A within ⅓ stop (it gives 68, +0.08 stop)."""
    ei = layers.predicted_ei(TUNGSTEN, filter_name="80A", film="5207")
    assert abs(np.log2(ei / 64.0)) < 1 / 3
    assert abs(np.log2(ei / 64.0)) < 0.15


def test_5207_is_daylight_balanced():
    """Unfiltered tungsten is far slower in blue than red on a daylight film (the reverse of
    5219 in daylight), and the 80A evens the layers out within 0.15 stop."""
    s = np.log2(layers.relative_speed(TUNGSTEN, film="5207"))
    assert s[0] < -1.0 and s[2] > 0.3
    f = np.log2(layers.relative_speed(TUNGSTEN, filter_name="80A", film="5207"))
    assert np.ptp(f) < 0.15


def test_dye_spectra_belong_to_the_film():
    a19, a07 = colour.dye_spectra(film="5219"), colour.dye_spectra(film="5207")
    assert a19.shape == a07.shape and not np.allclose(a19, a07)
    np.testing.assert_allclose(a07.max(axis=1), 1.0, atol=0.01)  # peak-normalized
    c = np.array([0.5, 0.6, 0.7])
    assert not np.allclose(colour.status_m_from_amounts(c, film="5219"),
                           colour.status_m_from_amounts(c, film="5207"))


def test_5207_midscale_neutral_is_total_density():
    """As on 5219, the midscale neutral includes D-min: neutral ≈ D-min + dyes."""
    wl = np.arange(410.0, 781.0, 2.0)
    n = colour.dye_curve("midscale_neutral", wl, "5207")
    a = np.vstack([colour.dmin_spectrum(wl, "5207"), colour.dye_spectra(wl, "5207")]).T
    x, *_ = np.linalg.lstsq(a, n, rcond=None)
    assert x[0] == pytest.approx(1.0, abs=0.05)
    assert np.sqrt(np.mean((a @ x - n) ** 2)) < 0.015


def test_printer_keeps_its_film():
    p = p23.Printer((1.8, 1.9, 1.8), film="5207")
    assert p.trimmed((1, 0, -1)).film == "5207"
    c = np.array([0.3, 0.4, 0.5])
    assert not np.allclose(p.print_log_exposure(c), p23.Printer((1.8, 1.9, 1.8)).print_log_exposure(c))
