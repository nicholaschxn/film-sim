"""Sanity checks on the digitized Double-X 5222 datasheet data (no PDF needed)."""

import numpy as np
import pytest

from filmsim.datasheet import load_csv, source_notes

D = "double_x_5222/"
FILES = ["characteristic_curves.csv", "mtf.csv", "spectral_sensitivity.csv",
         "inset_gamma_fog_vs_time.csv", "datasheet_values.csv"]


@pytest.mark.parametrize("name", FILES)
def test_every_file_names_its_source(name):
    notes = source_notes(D + name)
    assert notes and notes[0].startswith("source: KODAK Publication H-1-5222")


def test_characteristic_curves():
    c = load_csv(D + "characteristic_curves.csv")
    times = np.unique(c["dev_time_min"])
    assert list(times) == [4.0, 5.0, 6.5, 9.0, 12.0]
    for t in times:
        m = c["dev_time_min"] == t
        x, y = c["log_exposure_lux_s"][m], c["density"][m]
        assert np.all(np.diff(x) > 0)
        assert np.all(np.diff(y) > -0.005), f"{t} min curve is not monotonic"
        assert x[0] < -2.95 and x[-1] > -0.45
        # max slope over a 1.0 log E window agrees with Kodak's printed gamma
        step = np.median(np.diff(x))
        w = int(round(1.0 / step))
        slope = max(np.polyfit(x[i:i + w + 1], y[i:i + w + 1], 1)[0] for i in range(len(x) - w))
        assert slope == pytest.approx(c["gamma_label"][m][0], abs=0.035)
    # longer development -> higher density at every exposure in the straight line
    at = [np.interp(-1.0, c["log_exposure_lux_s"][c["dev_time_min"] == t],
                    c["density"][c["dev_time_min"] == t]) for t in times]
    assert np.all(np.diff(at) > 0)


def test_mtf():
    m = load_csv(D + "mtf.csv")
    f, r = m["frequency_cycles_per_mm"], m["response_percent"]
    assert np.all(np.diff(f) > 0)
    assert f[0] < 2.6 and f[-1] > 99
    assert 120 < r.max() < 130          # adjacency-effect overshoot
    assert 14 < r[-1] < 18              # ~15.6% at 100 c/mm


def test_spectral_sensitivity():
    s = load_csv(D + "spectral_sensitivity.csv")
    for d, lo, hi in [(0.3, 401, 670), (1.0, 420, 660)]:
        k = s["density_above_gross_fog"] == d
        wl = s["wavelength_nm"][k]
        assert np.all(np.diff(wl) > 0)
        assert wl[0] == pytest.approx(lo, abs=2) and wl[-1] == pytest.approx(hi, abs=2)
    # reaching D=1.0 needs more exposure than D=0.3 -> lower sensitivity everywhere
    a = s["density_above_gross_fog"] == 0.3
    b = s["density_above_gross_fog"] == 1.0
    wl = np.arange(430, 650, 10)
    hi = np.interp(wl, s["wavelength_nm"][a], s["log_sensitivity"][a])
    lo = np.interp(wl, s["wavelength_nm"][b], s["log_sensitivity"][b])
    assert np.all(hi - lo > 0.7)


def test_inset_gamma_rises_with_time():
    i = load_csv(D + "inset_gamma_fog_vs_time.csv")
    g = i["gamma"][~np.isnan(i["gamma"])]
    assert np.all(np.diff(g) > 0)
    assert g[0] == pytest.approx(0.50, abs=0.05) and g[-1] == pytest.approx(1.05, abs=0.08)


def test_scalar_values():
    v = load_csv(D + "datasheet_values.csv")
    vals = dict(zip(v["name"], v["value"]))
    assert vals["diffuse_rms_granularity"] == 14
    assert vals["exposure_index_daylight"] == 250
