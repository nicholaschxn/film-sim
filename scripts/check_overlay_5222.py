"""Step 1 checkpoint: plot each digitized CSV over the original datasheet graph.

Run scripts/digitize_5222.py first (it caches the graph images in out/step1/).
Writes out/step1/overlay_*.png (gitignored: they contain Kodak's graphics).

Red = digitized CSV points mapped back to pixels; cyan = calibration gridlines drawn
at the labelled axis values (they should sit exactly on the printed ticks/gridlines).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import digitize_5222 as dz  # noqa: E402
import digitize_common as dc  # noqa: E402

REPO = dz.REPO
DATA = REPO / "data/double_x_5222"
OUT = REPO / "out/step1"


def read(name):
    return dc.read_csv(DATA / name)


def figure(*args):
    dc.figure(OUT, *args)


def gamma_check(d):
    """Max slope over any 1.0 log-E window (least squares), vs Kodak's printed gamma."""
    print("dev time  printed gamma  digitized max slope (1.0 logE window)")
    for t in np.unique(d["dev_time_min"]):
        m = d["dev_time_min"] == t
        x, y = d["log_exposure_lux_s"][m], d["density"][m]
        best = max(np.polyfit(x[i:i + 51], y[i:i + 51], 1)[0] for i in range(len(x) - 50))
        print(f"{t:6g}    {d['gamma_label'][m][0]:.2f}           {best:.3f}")


def main():
    sens, mtf_img, spec = (np.load(OUT / f"{n}.npy") for n in ("sensitometry", "mtf", "spectral"))

    # sensitometry
    xa, ya, _ = dz.sensitometry(sens)
    d = read("characteristic_curves.csv")
    series = [(d["log_exposure_lux_s"][d["dev_time_min"] == t], d["density"][d["dev_time_min"] == t])
              for t in np.unique(d["dev_time_min"])]
    figure("characteristic_curves", sens, xa, ya, [-3, -2, -1, 0, 1], [0, 1, 2, 3, 4], series,
           [("toe", (95, 560, 260, 645)), ("upper ends", (330, 290, 490, 520))])
    gamma_check(d)

    # MTF
    xa, ya, _ = dz.mtf(mtf_img)
    d = read("mtf.csv")
    figure("mtf", mtf_img, xa, ya, [1, 2, 3, 4, 5, 10, 20, 50, 100, 200], [1, 5, 7, 10, 20, 30, 50, 70, 100, 200],
           [(d["frequency_cycles_per_mm"], d["response_percent"])],
           [("low frequency", (170, 90, 330, 140)), ("high frequency", (380, 110, 560, 300))])

    # spectral
    xa, ya, _ = dz.spectral(spec)
    d = read("spectral_sensitivity.csv")
    series = [(d["wavelength_nm"][d["density_above_gross_fog"] == k], d["log_sensitivity"][d["density_above_gross_fog"] == k])
              for k in (0.3, 1.0)]
    figure("spectral_sensitivity", spec, xa, ya, list(range(250, 751, 50)), [-1, 0, 1, 2, 3], series,
           [("400-500 nm", (280, 140, 480, 340)), ("red cut-off", (560, 190, 640, 490))])

    # inset
    xa, ya, _, _ = dz.inset(sens)
    d = read("inset_gamma_fog_vs_time.csv")
    ok = ~np.isnan(d["gamma"])
    okf = ~np.isnan(d["net_fog_axis_units"])
    figure("inset", sens, xa, ya, [4, 8, 12], [0, 0.4, 0.8, 1.2],
           [(d["dev_time_min"][ok], d["gamma"][ok]), (d["dev_time_min"][okf], d["net_fog_axis_units"][okf] / 50)],
           [("inset", (160, 262, 322, 398))])
    print("wrote", *sorted(p.name for p in OUT.glob("overlay_*.png")))


if __name__ == "__main__":
    main()
