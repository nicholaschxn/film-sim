"""Step 9 checkpoint: plot each digitized 5219 / 2383 / 5207 CSV over its original graph.

Run scripts/digitize_5219.py, scripts/digitize_2383.py and scripts/digitize_5207.py first
(they cache the graph images in out/step9/ and out/250d/). Writes
out/step9/<stock>/overlay_*.png and out/250d/5207/overlay_*.png (gitignored: they contain
Kodak's graphics).

Red = CSV points mapped back to pixels (one colour per curve in the zooms would hide
the ink, so all are red); cyan = calibration lines at the labelled axis values.

Usage:
    python scripts/check_overlay_colour.py [5219|2383|5207]   (default: all)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import digitize_2383 as d83  # noqa: E402
import digitize_5207 as d07  # noqa: E402
import digitize_5219 as d19  # noqa: E402
import digitize_common as dc  # noqa: E402

REPO = dc.REPO


def series(d, key, x, y, keys=None):
    keys = keys if keys is not None else list(dict.fromkeys(d[key]))
    return [(d[x][d[key] == k], d[y][d[key] == k]) for k in keys]


def check_5219():
    data, out = REPO / "data/vision3_5219", REPO / "out/step9/5219"
    img = {n: np.load(out / f"{n}.npy") for n in d19.GRAPHS}

    xa, ya, _ = d19.sensitometry(img["sensitometry"])
    d = dc.read_csv(data / "characteristic_curves.csv")
    dc.figure(out, "characteristic_curves", img["sensitometry"], xa, ya, [-4, -3, -2, -1, 0, 1], [0, 1, 2, 3],
              series(d, "layer", "log_exposure_lux_s", "density"),
              [("toe", (85, 470, 300, 640)), ("shoulder", (480, 120, 655, 360))])

    xa, ya, ga, _, _ = d19.granularity(img["granularity"])
    d = dc.read_csv(data / "rms_granularity.csv")
    m = d["quantity"] == "density"
    dens = [(d["log_relative_exposure"][m & (d["layer"] == k)], d["value"][m & (d["layer"] == k)]) for k in "RGB"]
    m = d["quantity"] == "sigma_d"
    # grain values mapped to the density axis's pixel scale, so one figure shows both
    grain = [(d["log_relative_exposure"][m & (d["layer"] == k)],
              ya.to_value(ga.to_pixel(d["value"][m & (d["layer"] == k)]))) for k in "RGB"]
    dc.figure(out, "rms_granularity", img["granularity"], xa, ya, [0, 1, 2, 3, 4, 5], [0, 1, 2, 3], dens + grain,
              [("grain crossings", (60, 270, 260, 430)), ("right end", (330, 300, 510, 420))])

    xa, ya, _ = d19.mtf(img["mtf"])
    d = dc.read_csv(data / "mtf.csv")
    dc.figure(out, "mtf", img["mtf"], xa, ya, [1, 2, 5, 10, 20, 50, 100], [10, 20, 50, 100, 200],
              series(d, "layer", "frequency_cycles_per_mm", "response_percent"),
              [("low frequency", (180, 115, 420, 175)), ("high frequency", (400, 120, 540, 310))])

    xa, ya, _ = d19.spectral(img["spectral"])
    d = dc.read_csv(data / "spectral_sensitivity.csv")
    dc.figure(out, "spectral_sensitivity", img["spectral"], xa, ya, list(range(250, 751, 50)), [0, 1, 2, 3, 4],
              series(d, "layer", "wavelength_nm", "log_sensitivity"),
              [("crossings", (400, 200, 600, 500)), ("yellow top", (250, 150, 480, 280))])

    xa, ya, _ = d19.dye(img["dye"])
    d = dc.read_csv(data / "spectral_dye_density.csv")
    dc.figure(out, "spectral_dye_density", img["dye"], xa, ya, list(range(400, 801, 50)),
              [-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8],
              series(d, "curve", "wavelength_nm", "density"),
              [("400-520 nm", (96, 250, 280, 610)), ("600-800 nm", (420, 280, 662, 600))])


def check_2383():
    data, out = REPO / "data/vision_2383", REPO / "out/step9/2383"
    img = {n: np.load(out / f"{n}.npy") for n in d83.GRAPHS}

    xa, ya, _ = d83.sensitometry(img["sensitometry"])
    d = dc.read_csv(data / "characteristic_curves.csv")
    dc.figure(out, "characteristic_curves", img["sensitometry"], xa, ya, [-3, -2, -1, 0, 1, 2, 3], [0, 1, 2, 3, 4],
              series(d, "layer", "log_exposure_lux_s", "density"),
              [("toe", (190, 380, 360, 440)), ("shoulder", (300, 165, 440, 230))])

    xa, ya, ga, _, _ = d83.granularity(img["granularity"])
    d = dc.read_csv(data / "rms_granularity.csv")
    m = d["quantity"] == "density"
    dens = [(d["log_exposure_lux_s"][m & (d["layer"] == k)], d["value"][m & (d["layer"] == k)]) for k in "RGB"]
    m = d["quantity"] == "sigma_d"
    grain = [(d["log_exposure_lux_s"][m & (d["layer"] == k)],
              ya.to_value(ga.to_pixel(d["value"][m & (d["layer"] == k)]))) for k in "RGB"]
    dc.figure(out, "rms_granularity", img["granularity"], xa, ya, [0, 1, 2, 3], [0, 1, 2, 3, 4], dens + grain,
              [("crossings", (130, 200, 245, 345)), ("top", (180, 80, 245, 200))])

    xa, ya, _ = d83.mtf(img["mtf"])
    d = dc.read_csv(data / "mtf.csv")
    dc.figure(out, "mtf", img["mtf"], xa, ya, [1, 2, 5, 10, 20, 50, 100], [10, 20, 50, 100, 200],
              series(d, "layer", "frequency_cycles_per_mm", "response_percent"),
              [("curves", (120, 105, 390, 205))])

    xa, ya, _ = d83.spectral(img["spectral"])
    d = dc.read_csv(data / "spectral_sensitivity.csv")
    dc.figure(out, "spectral_sensitivity", img["spectral"], xa, ya, list(range(250, 751, 50)), [1, 0, -1, -2, -3],
              series(d, "layer", "wavelength_nm", "log_sensitivity"),
              [("short-wave", (125, 40, 240, 295)), ("long-wave", (240, 100, 392, 295))])

    xa, ya, _ = d83.dye(img["dye"])
    d = dc.read_csv(data / "spectral_dye_density.csv")
    dc.figure(out, "spectral_dye_density", img["dye"], xa, ya, list(range(250, 751, 50)),
              [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4], series(d, "curve", "wavelength_nm", "density"),
              [("short-wave", (115, 80, 260, 345)), ("long-wave", (240, 60, 372, 345))])


def check_5207():
    data, out = REPO / "data/vision3_5207", REPO / "out/250d/5207"
    img = {n: np.load(out / f"{n}.npy") for n in d07.GRAPHS}

    xa, ya, _ = d07.sensitometry(img["sensitometry"])
    d = dc.read_csv(data / "characteristic_curves.csv")
    dc.figure(out, "characteristic_curves", img["sensitometry"], xa, ya, [-3.7, -2.5, -1.3, -0.1, 1.1], [0, 1, 2, 3],
              series(d, "layer", "log_exposure_lux_s", "density"),
              [("toe", (88, 440, 300, 600)), ("shoulder", (450, 100, 632, 330))])

    xa, ya, ga, _, _ = d07.granularity(img["granularity"])
    d = dc.read_csv(data / "rms_granularity.csv")
    m = d["quantity"] == "density"
    dens = [(d["log_relative_exposure"][m & (d["layer"] == k)], d["value"][m & (d["layer"] == k)]) for k in "RGB"]
    m = d["quantity"] == "sigma_d"
    grain = [(d["log_relative_exposure"][m & (d["layer"] == k)],
              ya.to_value(ga.to_pixel(d["value"][m & (d["layer"] == k)]))) for k in "RGB"]
    dc.figure(out, "rms_granularity", img["granularity"], xa, ya, [0, 1, 2, 3, 4, 5], [0, 1, 2, 3], dens + grain,
              [("grain left", (60, 320, 260, 430)), ("right end", (300, 300, 506, 420))])

    xa, ya, _ = d07.mtf(img["mtf"])
    d = dc.read_csv(data / "mtf.csv")
    dc.figure(out, "mtf", img["mtf"], xa, ya, [1, 2, 5, 10, 20, 50, 100], [10, 20, 50, 100, 200],
              series(d, "layer", "frequency_cycles_per_mm", "response_percent"),
              [("low frequency", (170, 110, 400, 170)), ("high frequency", (360, 115, 505, 300))])

    xa, ya, _ = d07.spectral(img["spectral"])
    d = dc.read_csv(data / "spectral_sensitivity.csv")
    dc.figure(out, "spectral_sensitivity", img["spectral"], xa, ya, list(range(250, 751, 50)), [0, 1, 2, 3, 4],
              series(d, "layer", "wavelength_nm", "log_sensitivity"),
              [("crossings", (350, 380, 540, 520)), ("tops", (220, 320, 640, 400))])

    xa, ya, _ = d07.dye(img["dye"])
    d = dc.read_csv(data / "spectral_dye_density.csv")
    dc.figure(out, "spectral_dye_density", img["dye"], xa, ya, list(range(400, 801, 50)),
              [-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8],
              series(d, "curve", "wavelength_nm", "density"),
              [("400-560 nm", (105, 330, 320, 630)), ("600-800 nm", (380, 330, 646, 630))])


OUT = {"5219": "out/step9/5219", "2383": "out/step9/2383", "5207": "out/250d/5207"}


def main():
    which = sys.argv[1:] or ["5219", "2383", "5207"]
    if "5219" in which:
        check_5219()
    if "2383" in which:
        check_2383()
    if "5207" in which:
        check_5207()
    for s in which:
        d = REPO / OUT[s]
        print("wrote", *sorted(p.name for p in d.glob("overlay_*.png") if not p.name.startswith("overlay_raw")))


if __name__ == "__main__":
    main()
