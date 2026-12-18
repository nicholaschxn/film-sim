"""Sanity checks on the digitized VISION3 5219 and VISION 2383 datasheet data (no PDF needed).

These guard against digitizing errors that an overlay can hide (swapped curves at
crossings, branches averaged together, lost toe or plateau) by checking monotonicity,
layer order, and the physical relations between curves.
"""

import numpy as np
import pytest

from filmsim.datasheet import load_csv, source_notes

N = "vision3_5219/"
P = "vision_2383/"
GRAPH_FILES = ["characteristic_curves.csv", "rms_granularity.csv", "mtf.csv",
               "spectral_sensitivity.csv", "spectral_dye_density.csv"]


def curves(path, key, x, y):
    d = load_csv(path)
    return {k: (d[x][d[key] == k].astype(float), d[y][d[key] == k].astype(float))
            for k in dict.fromkeys(d[key])}


def max_slope(x, y, window=1.0):
    w = int(round(window / np.median(np.diff(x))))
    return max(np.polyfit(x[i:i + w + 1], y[i:i + w + 1], 1)[0] for i in range(len(x) - w))


def smooth(y, max_second_diff):
    """No zig-zags: a branch swap or two branches averaged shows up as a large second
    difference (typically 0.1-0.5). Thresholds sit just above each graph's pixel jitter."""
    return np.abs(np.diff(y, 2)).max() <= max_second_diff


@pytest.mark.parametrize("stock,pub", [(N, "H-1-5219"), (P, "H-1-2383")])
@pytest.mark.parametrize("name", GRAPH_FILES + ["datasheet_values.csv"])
def test_every_file_names_its_source(stock, pub, name):
    notes = source_notes(stock + name)
    assert notes and notes[0].startswith(f"source: KODAK Publication {pub}")


# --------------------------------------------------------------------------- 5219


def test_5219_characteristic_curves():
    c = curves(N + "characteristic_curves.csv", "layer", "log_exposure_lux_s", "density")
    assert set(c) == {"R", "G", "B"}
    for layer, (x, y) in c.items():
        assert np.all(np.diff(x) > 0)
        assert np.all(np.diff(y) > -0.005), layer
        assert x[0] < -3.9 and x[-1] > 0.95
        assert 0.42 < max_slope(x, y) < 0.6, layer   # ECN-2 negative gamma ~0.5
        assert smooth(y, 0.02), layer
    dmin = {k: v[1][0] for k, v in c.items()}
    assert dmin["R"] < dmin["G"] < dmin["B"]         # orange mask: B and G base densest
    assert dmin["R"] == pytest.approx(0.19, abs=0.03)


def test_5219_granularity():
    d = load_csv(N + "rms_granularity.csv")
    sig = {}
    for layer in "RGB":
        m = d["layer"] == layer
        dens = d["value"][m & (d["quantity"] == "density")]
        s = d["value"][m & (d["quantity"] == "sigma_d")]
        assert np.all(np.diff(dens) > -0.005), layer
        assert 0.004 < s.min() and s.max() < 0.035, layer
        # 0.04 decade: from 0.95 to 1.45 the green grain is the jagged ink edge of the
        # dots merged into the blue density line (1 px = 0.007 decade)
        assert smooth(np.log10(s), 0.04), layer
        sig[layer] = np.exp(np.mean(np.log(s)))
    assert sig["B"] > sig["G"] > sig["R"]            # blue record is the grainiest


def test_5219_mtf():
    c = curves(N + "mtf.csv", "layer", "frequency_cycles_per_mm", "response_percent")
    for layer, (f, r) in c.items():
        assert np.all(np.diff(f) > 0)
        assert f[0] < 2.6 and f[-1] > 79
        assert 100 < r.max() < 112, layer            # small adjacency overshoot
    at80 = {k: np.interp(79, f, r) for k, (f, r) in c.items()}
    assert at80["R"] > at80["G"] > at80["B"]         # deeper layers are sharper for red light


def test_5219_spectral_sensitivity():
    c = curves(N + "spectral_sensitivity.csv", "layer", "wavelength_nm", "log_sensitivity")
    peaks = {k: (wl[np.argmax(s)], s.max()) for k, (wl, s) in c.items()}
    assert 380 < peaks["yellow_forming"][0] < 470
    assert 530 < peaks["magenta_forming"][0] < 570
    assert 620 < peaks["cyan_forming"][0] < 680
    assert peaks["yellow_forming"][1] > peaks["magenta_forming"][1] > peaks["cyan_forming"][1]
    for layer, (wl, s) in c.items():
        assert np.all(np.diff(wl) > 0)


def test_5219_dye_density():
    c = curves(N + "spectral_dye_density.csv", "curve", "wavelength_nm", "density")
    for dye, (lo, hi) in {"yellow": (430, 460), "magenta": (530, 555), "cyan": (665, 700)}.items():
        wl, d = c[dye]
        assert d.max() == pytest.approx(1.0, abs=0.02), dye     # Kodak peak-normalizes them
        assert lo < wl[np.argmax(d)] < hi, dye
        assert smooth(d, 0.03), dye
    # beyond 700 nm only cyan absorbs: the neutral stays below the peak-normalized cyan
    wl = np.arange(700, 798, 2.0)
    assert np.all(np.interp(wl, *c["midscale_neutral"]) < np.interp(wl, *c["cyan"]) + 0.005)


def test_5219_scalar_values():
    v = load_csv(N + "datasheet_values.csv")
    vals = dict(zip(v["name"], v["value"]))
    assert vals["exposure_index_tungsten_3200k"] == "500"
    assert vals["exposure_index_daylight_5500k"] == "320"
    assert vals["granularity_aperture_um"] == "48"


# --------------------------------------------------------------------------- 2383


def test_2383_characteristic_curves():
    c = curves(P + "characteristic_curves.csv", "layer", "log_exposure_lux_s", "density")
    for layer, (x, y) in c.items():
        # 1 px = 0.016 D on this small graph; the overlapping G/R toes jitter by 1 px
        assert np.all(np.diff(y) > -0.02), layer
        assert 4.0 < y.max() < 4.2, layer            # shared plateau
        assert y[0] < 0.15, layer                    # each curve starts at D-min
        assert 3.0 < max_slope(x, y) < 4.0, layer    # print film is high contrast
        assert smooth(y, 0.03), layer
    at1 = {k: np.interp(1.0, y, x) for k, (x, y) in c.items()}
    assert at1["B"] < at1["G"] < at1["R"]


def test_2383_granularity():
    d = load_csv(P + "rms_granularity.csv")
    for layer in "RGB":
        m = d["layer"] == layer
        dens = d["value"][m & (d["quantity"] == "density")]
        s = d["value"][m & (d["quantity"] == "sigma_d")]
        assert np.all(np.diff(dens) > -0.01), layer
        assert 0.002 < s.min() and s.max() < 0.07, layer
        assert smooth(np.log10(s), 0.04), layer
    # at mid density the blue record is the grainiest
    x = d["log_exposure_lux_s"]
    at = {k: np.interp(1.5, x[(d["layer"] == k) & (d["quantity"] == "sigma_d")],
                       d["value"][(d["layer"] == k) & (d["quantity"] == "sigma_d")]) for k in "RGB"}
    assert at["B"] > at["R"] and at["B"] > at["G"]


def test_2383_mtf():
    c = curves(P + "mtf.csv", "layer", "frequency_cycles_per_mm", "response_percent")
    for layer, (f, r) in c.items():
        assert f[0] < 2.6 and f[-1] > 79
        assert 100 < r.max() < 112, layer
    at80 = {k: np.interp(79, f, r) for k, (f, r) in c.items()}
    assert at80["G"] > at80["R"] > at80["B"]


def test_2383_spectral_sensitivity():
    c = curves(P + "spectral_sensitivity.csv", "layer", "wavelength_nm", "log_sensitivity")
    peaks = {k: (wl[np.argmax(s)], s.max()) for k, (wl, s) in c.items()}
    assert 440 < peaks["yellow_forming"][0] < 490
    assert 530 < peaks["magenta_forming"][0] < 570
    assert 670 < peaks["cyan_forming"][0] < 710
    # print film: far more blue-sensitive than red-sensitive
    assert peaks["yellow_forming"][1] - peaks["cyan_forming"][1] > 1.5
    for (wl, s) in c.values():
        assert s.min() >= -3.02                      # graph floor


def test_2383_dye_density():
    c = curves(P + "spectral_dye_density.csv", "curve", "wavelength_nm", "density")
    for dye, (lo, hi) in {"yellow": (430, 460), "magenta": (530, 560), "cyan": (640, 675)}.items():
        wl, d = c[dye]
        assert lo < wl[np.argmax(d)] < hi, dye
        # 0.05 D: the small graph (1.6 nm/px) puts 4-5 rows in a pixel column on the steep
        # flanks, so 2 nm samples jitter by up to ~0.04 D
        assert smooth(d, 0.05), dye
    # the visual neutral is made of these dye amounts: it is at least each one of them
    wl = np.arange(400, 740, 2.0)
    neutral = np.interp(wl, *c["visual_neutral"])
    for dye in ("yellow", "magenta", "cyan"):
        assert np.all(neutral >= np.interp(wl, *c[dye]) - 0.01), dye


def test_2383_scalar_values():
    v = load_csv(P + "datasheet_values.csv")
    vals = dict(zip(v["name"], v["value"]))
    assert vals["process"] == "ECP-2E"
    assert vals["sensitometry_exposure_time_s"] == "0.002"
