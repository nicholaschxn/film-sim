"""Digitize the graphs in the EASTMAN DOUBLE-X 5222/7222 datasheet into CSV.

Source: KODAK Publication H-1-5222, "EASTMAN DOUBLE-X Negative Film 5222 / 7222,
Technical Data", March 2022 (revised 3-22).

The datasheet's graphs are embedded raster images (~740 px wide), not vector paths,
so curves are traced from pixels; see scripts/digitize_common.py for the method.

Usage:
    python scripts/digitize_5222.py [--pdf datasheets/DOUBLEX-Technical-Data-EN.pdf]
                                    [--out data/double_x_5222] [--debug out/step1]

The PDF itself is not redistributed (see README for the Kodak link).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from digitize_common import REPO, Axis, extract_graphs, resample, trace, trace_both_ways, trace_family  # noqa: E402
from digitize_common import header as _header  # noqa: E402

SOURCE = 'KODAK Publication H-1-5222, "EASTMAN DOUBLE-X Negative Film 5222 / 7222", March 2022 (revised 3-22)'

# (page index, image xref, expected width x height) for each graph in the March 2022 PDF.
GRAPHS = {
    "mtf": (1, 5, (741, 615)),
    "sensitometry": (2, 10, (734, 751)),
    "spectral": (2, 11, (740, 688)),
}


def header(lines: list[str]) -> str:
    return _header(SOURCE, "scripts/digitize_5222.py", lines)


# --------------------------------------------------------------------------- graphs


def sensitometry(img):
    """Characteristic curves: 5 development times. Axes from tick marks."""
    xa = Axis([101, 243, 385, 526, 668], [-3, -2, -1, 0, 1])
    ya = Axis([666, 524, 383, 241, 100], [0, 1, 2, 3, 4])
    # (dev time min, gamma label, seed y at x=464, where all five curves are well separated)
    curves = [(12.0, 1.05, 313), (9.0, 0.84, 386), (6.5, 0.66, 434), (5.0, 0.56, 469), (4.0, 0.50, 490)]
    tracks = trace_family(img, 464, [y for _, _, y in curves], 102, 520, region=(102, 280, 476, 665), gate=5)
    return xa, ya, [(t, g, pts) for (t, g, _), pts in zip(curves, tracks)]


def mtf(img):
    xa = Axis([95, 161, 200, 229, 249, 315, 384, 473, 540, 605], [1, 2, 3, 4, 5, 10, 20, 50, 100, 200], log=True)
    ya = Axis([61, 120, 152, 182, 227, 263, 325, 357, 388, 530], [200, 100, 70, 50, 30, 20, 10, 7, 5, 1], log=True)
    rows = (61, 120, 152, 182, 227, 263, 325, 357, 388, 530)
    cols = (95, 161, 200, 229, 249, 315, 384, 473, 540, 605, 716)
    pts = trace_both_ways(img, (280, 104), 150, 560, grid_rows=rows, grid_cols=cols, gate=6, steep=None,
                          region=(96, 62, 715, 395))
    return xa, ya, pts


def spectral(img):
    xa = Axis([103, 165, 227, 288, 350, 412, 473, 535, 597, 658, 719], list(range(250, 751, 50)))
    ya = Axis([48, 164, 280, 397, 513], [3, 2, 1, 0, -1])
    rows = (48, 164, 280, 397, 513)
    cols = (103, 165, 227, 288, 350, 412, 473, 535, 597, 658, 719)
    out = []
    for dens, seed in [(0.3, (380, 187)), (1.0, (380, 308))]:
        left = trace(img, seed, -1, 280, grid_rows=rows, grid_cols=cols, gate=5, steep=None,
                     region=(104, 49, 718, 512))[::-1]
        right = trace(img, seed, +1, 700, grid_rows=rows, grid_cols=cols, gate=5, steep=1.5,
                      region=(104, 49, 718, 512))
        out.append((dens, np.vstack([left[:-1], right])))
    return xa, ya, out


def inset(img):
    """Gamma vs development time and net fog vs development time (small inset; low precision)."""
    xa = Axis([208, 249, 291], [4, 8, 12])
    ya = Axis([391.5, 348, 309, 271.5], [0.0, 0.4, 0.8, 1.2], piecewise=True)
    rows = (271, 272, 309, 348, 391, 392)
    cols = (167, 168, 208, 249, 291, 314, 315)
    region = (169, 273, 314, 391)
    gamma = trace_both_ways(img, (270, 307), 205, 295, grid_rows=rows, grid_cols=cols, gate=4,
                            steep=None, region=region)
    fog = trace_both_ways(img, (270, 387), 205, 295, grid_rows=rows, grid_cols=cols, gate=3,
                          steep=None, region=region)
    return xa, ya, gamma, fog


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", type=Path, default=REPO / "datasheets/DOUBLEX-Technical-Data-EN.pdf")
    ap.add_argument("--out", type=Path, default=REPO / "data/double_x_5222")
    ap.add_argument("--debug", type=Path, default=REPO / "out/step1",
                    help="where to write raw traces and graph images for the overlay check (gitignored)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.debug.mkdir(parents=True, exist_ok=True)

    imgs = extract_graphs(args.pdf, GRAPHS)
    for name, im in imgs.items():
        np.save(args.debug / f"{name}.npy", im)
    traces = {}

    # --- characteristic curves
    xa, ya, curves = sensitometry(imgs["sensitometry"])
    rows = []
    grid = np.round(np.arange(-3.0, 1.0 + 1e-9, 0.02), 4)
    for t, g, pts in curves:
        logE, D = xa.to_value(pts[:, 0]), ya.to_value(pts[:, 1])
        gx, gy = resample(logE, D, grid)
        rows += [(t, g, a, b) for a, b in zip(gx, gy)]
        traces[f"sensitometry_{t:g}min"] = pts
    with open(args.out / "characteristic_curves.csv", "w") as f:
        f.write(header([
            "graph: 'Sensitometric Curves', page 3 (left)",
            "exposure: daylight, 1/50 s, intensity-scale sensitometer",
            "processing: KODAK Developer D-96 at 21 C (70 F); development time per curve",
            "densitometry: Status M (Blue); density includes base + fog",
            "log_exposure: log10(lux-seconds); the graph's bar notation 3.0(bar) = -3.0",
            f"x axis: {xa.describe()}",
            f"y axis: {ya.describe()}",
            "precision: 1 px = 0.0071 log E = 0.0071 D; curves within ~2 px of each other merge in the toe",
            "gamma_label is Kodak's printed gamma for that curve, not computed here",
        ]))
        f.write("dev_time_min,gamma_label,log_exposure_lux_s,density\n")
        for t, g, a, b in rows:
            f.write(f"{t:g},{g:.2f},{a:.3f},{b:.4f}\n")

    # --- MTF
    xa, ya, pts = mtf(imgs["mtf"])
    traces["mtf"] = pts
    f_, r_ = xa.to_value(pts[:, 0]), ya.to_value(pts[:, 1])
    lg = np.round(np.arange(0.0, np.log10(200) + 1e-9, 0.02), 4)
    gx, gy = resample(np.log10(f_), r_, lg)
    with open(args.out / "mtf.csv", "w") as f:
        f.write(header([
            "graph: 'Modulation-Transfer Function Curves', page 2",
            "exposure: tungsten; processing: KODAK Developer D-96 at 21 C (70 F), recommended control gamma",
            "densitometry: diffuse visual",
            f"x axis: {xa.describe()}",
            f"y axis: {ya.describe()}",
            "precision: 1 px = 0.0045 decade in frequency, 0.0049 decade in response (~1.1%)",
            "sampled every 0.02 decade in frequency",
        ]))
        f.write("frequency_cycles_per_mm,response_percent\n")
        for a, b in zip(gx, gy):
            f.write(f"{10**a:.3f},{b:.2f}\n")

    # --- spectral sensitivity
    xa, ya, curves = spectral(imgs["spectral"])
    wl = np.arange(250.0, 751.0, 2.0)
    with open(args.out / "spectral_sensitivity.csv", "w") as f:
        f.write(header([
            "graph: 'Spectral Sensitivity Curves', page 3 (right)",
            "exposure: 1.4 s; processing: KODAK Developer D-96 at 21 C (70 F) to recommended control gamma",
            "densitometry: diffuse visual",
            "log_sensitivity = log10(1 / exposure in erg/cm^2 required to reach the stated density above gross fog)",
            f"x axis: {xa.describe()}",
            f"y axis: {ya.describe()}",
            "precision: 1 px = 0.81 nm, 0.0086 log sensitivity; the long-wavelength cut-off is steep,",
            "  so there a 1 px error in x is ~0.1 in log sensitivity",
            "sampled every 2 nm over the traced range only",
        ]))
        f.write("density_above_gross_fog,wavelength_nm,log_sensitivity\n")
        for dens, pts in curves:
            traces[f"spectral_D{dens}"] = pts
            gx, gy = resample(xa.to_value(pts[:, 0]), ya.to_value(pts[:, 1]), wl)
            for a, b in zip(gx, gy):
                f.write(f"{dens:.1f},{a:.1f},{b:.4f}\n")

    # --- inset
    xa, ya, gpts, fpts = inset(imgs["sensitometry"])
    traces["inset_gamma"], traces["inset_fog"] = gpts, fpts
    times = np.arange(4.0, 12.01, 0.5)
    with open(args.out / "inset_gamma_fog_vs_time.csv", "w") as f:
        f.write(header([
            "graph: inset 'Time-Gamma' and 'Time-Fog' inside 'Sensitometric Curves', page 3",
            "processing: KODAK Developer D-96 at 21 C (70 F); densitometry: Status M (Blue) assumed (same graph)",
            f"x axis (development time, min): {xa.describe()}",
            f"left y axis (gamma): {ya.describe()}  [tick spacing is uneven in the raster]",
            "right y axis 'NET FOG DENSITY' is labelled 10 and 20; the '20' label is level with gamma 0.4,",
            "  so net_fog_axis_units = gamma_axis_value * 50. Units are not stated; most likely density x 100",
            "  (i.e. 20 = 0.20). The '10' tick sits ~2 px off this scale.",
            "precision: LOW. Inset is ~150 x 120 px; 1 px = 0.1 min, ~0.01 gamma, ~0.5 fog-axis units.",
            "  The fog trace runs along the bottom axis line. Use for trends and cross-checks only.",
        ]))
        f.write("dev_time_min,gamma,net_fog_axis_units\n")
        def at(pts, scale):
            # the traces stop ~1 px short of the 4 and 12 min gridlines (masked);
            # hold the end value over that last <=0.25 min, otherwise leave blank
            t, v = xa.to_value(pts[:, 0]), ya.to_value(pts[:, 1]) * scale
            o = np.argsort(t)
            t, v = t[o], v[o]
            ok = (times >= t[0] - 0.25) & (times <= t[-1] + 0.25)
            return np.where(ok, np.interp(times, t, v), np.nan)

        for t, gi, fi in zip(times, at(gpts, 1.0), at(fpts, 50.0)):
            f.write(f"{t:g},{gi:.3f},{fi:.2f}\n")

    np.savez(args.debug / "traces.npz", **traces)
    for k, v in traces.items():
        print(f"{k:24s} {len(v):4d} pts  x {v[:, 0].min():.0f}-{v[:, 0].max():.0f}")


if __name__ == "__main__":
    main()
