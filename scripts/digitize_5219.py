"""Digitize the graphs in the KODAK VISION3 500T 5219/7219 datasheet into CSV.

Source: KODAK Publication H-1-5219, "KODAK VISION3 500T Color Negative Film 5219 / 7219,
Technical Data", March 2022 (revised 3-22).

The graphs are embedded raster images; see scripts/digitize_common.py for the method.
Curve-specific handling:

* Gridlines are repainted from their neighbours (``remove_grid``) before tracing
  families of curves, so a curve crossing a gridline stays continuous.
* The granularity graph's grain curves are dotted. Dots are separated from the solid
  density curves by connected-component size and joined along x before tracing.
* Overlapping curves (MTF R and G below ~20 c/mm) cannot be told apart; where they
  merge, the run is split by line width as in the 5222 toe.

Usage:
    python scripts/digitize_5219.py [--pdf datasheets/VISION3_5219_7219_Technical-data.pdf]
                                    [--out data/vision3_5219] [--debug out/step9/5219]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import digitize_common as dc  # noqa: E402
from digitize_common import REPO, Axis  # noqa: E402

SOURCE = ('KODAK Publication H-1-5219, "KODAK VISION3 500T Color Negative Film 5219 / 7219", '
          'March 2022 (revised 3-22)')

# (page index, image xref, expected width x height) in the March 2022 PDF
GRAPHS = {
    "granularity": (2, 8, (587, 574)),
    "sensitometry": (2, 9, (673, 732)),
    "mtf": (2, 10, (748, 625)),
    "spectral": (3, 15, (782, 715)),
    "dye": (3, 17, (686, 722)),
}


def header(lines: list[str]) -> str:
    return dc.header(SOURCE, "scripts/digitize_5219.py", lines)


# --------------------------------------------------------------------------- graphs


def sensitometry(img):
    """R/G/B characteristic curves. The top log E axis ticks are unevenly drawn
    (interior ticks up to ~7 px off a straight line through the frame-edge ticks), so
    the axis is a least-squares fit over all six; the residual is recorded."""
    xa = Axis([85, 197, 305.5, 417.5, 542, 651.5], [-4, -3, -2, -1, 0, 1])
    ya = Axis([667.5, 479, 290.5, 101.5], [0, 1, 2, 3])
    names = ["B", "G", "R"]  # top to bottom
    tracks = dc.trace_family(img, 400, [330.5, 372.5, 473.5], 88, 649, region=(87, 104, 650, 666), gate=5)
    return xa, ya, dict(zip(names, tracks))


MTF_ROWS = (78, 79, 139, 140, 171, 172, 201, 246, 247, 282, 283, 343, 344, 375, 376, 405, 406, 450, 451, 486,
            487, 547, 548)
MTF_COLS = (101, 102, 169, 208, 209, 236, 258, 325, 392, 393, 481, 482, 549, 616, 617, 723, 724)


def mtf(img):
    xa = Axis([101.5, 169, 208.5, 236, 258, 325, 392.5, 481.5, 549, 616.5, 723.5],
              [1, 2, 3, 4, 5, 10, 20, 50, 100, 200, 600], log=True)
    ya = Axis([78.5, 139.5, 171.5, 201, 246.5, 282.5, 343.5, 375.5, 405.5, 450.5, 486.5, 547.5],
              [200, 100, 70, 50, 30, 20, 10, 7, 5, 3, 2, 1], log=True)
    clean = dc.remove_grid(img, MTF_ROWS, MTF_COLS)
    names = ["R", "G", "B"]  # top to bottom at 440 px (~37 c/mm)
    tracks = dc.trace_family(clean, 440, [157.5, 164.5, 196], 185, 530, region=(103, 80, 530, 400), gate=5)
    return xa, ya, dict(zip(names, tracks))


SPEC_ROWS = (74, 75, 76, 77, 196, 197, 317, 318, 438, 439, 558, 559, 560, 561)
SPEC_COLS = (109, 110, 111, 174, 238, 239, 302, 303, 366, 367, 430, 431, 494, 495, 558, 559, 622, 623, 686, 687,
             749, 750, 751, 752)


def spectral(img):
    xa = Axis([110, 174, 238.5, 302.5, 366.5, 430.5, 494.5, 558.5, 622.5, 686.5, 750.5],
              list(range(250, 751, 50)))
    ya = Axis([75.5, 196.5, 317.5, 438.5, 559.5], [4, 3, 2, 1, 0])
    region = (112, 78, 748, 557)
    kw = dict(grid_rows=SPEC_ROWS, grid_cols=SPEC_COLS, gate=5, steep=1.5, region=region)

    def both(seed, x0, x1, img_=img):
        return np.vstack([dc.trace(img_, seed, -1, x0, **kw)[::-1][:-1], dc.trace(img_, seed, +1, x1, **kw)])

    # steep flanks cross each other, so they are traced row by row with the crossing
    # tracer (straight-line prediction, merged runs coasted over) on a grid-free copy
    nogrid = dc.remove_grid(img, rows=SPEC_ROWS, cols=SPEC_COLS)

    def rows_both(seed, y0, y1):
        return np.vstack([dc.trace_crossing_rows(nogrid, seed, -1, y0, region=region)[::-1][:-1],
                          dc.trace_crossing_rows(nogrid, seed, +1, y1, region=region)])

    out = {}
    # magenta: one pass, except the steep long-wave flank (from 530 px), traced row by row.
    # It crosses cyan's flank at a shallow angle near row 328 (~594 nm), where even the
    # crossing tracer swaps lines, so the flank is traced above (rows 258-318) and below
    # (338-470) the crossing and the ~3 nm between is bridged by interpolation.
    m = both((470, 247), 350, 530)
    m = m[m[:, 0] < 530]  # the tracker's row mode carries on down the flank; drop that part
    above = rows_both((539, 298), 258, 318)
    below = rows_both((552, 403), 338, 470)
    flank = dc.join(above, below)
    out["magenta"] = dc.join(m, flank[flank[:, 0] > m[-1, 0]])
    # The column tracer's row mode follows steep flanks past its x stop and swaps lines at
    # crossings, so every column pass below is cut where its flank begins (rows chosen
    # where the column pass and the row trace still agree) and the flank is row-traced.
    # yellow: the top in columns down to row 198, then the steep long-wave flank row by
    # row, through the crossing with magenta, down to its tip at ~528 nm (which touches
    # cyan's small hump)
    top = dc.trace(img, (330, 175), -1, 250, **kw)[::-1][:-1]
    top = np.vstack([top, dc.trace(img, (330, 175), +1, 425, **kw)])
    top = top[(top[:, 0] < 330) | (top[:, 1] <= 198)]  # cut the right side only
    flank = rows_both((455, 383), 199, 470)
    out["yellow"] = dc.join(top, flank)
    # cyan: the main band in columns; the steep short-wave flank row by row down to the
    # dip at ~548 nm; then the small hump at 510-548 nm in columns. Kodak drew yellow's
    # tip ending on top of the hump (x 462-472 px), so the hump's two sides are traced
    # separately and the top is bridged by interpolation.
    main = np.vstack([dc.trace(img, (600, 271), -1, 545, **kw)[::-1][:-1], dc.trace(img, (600, 271), +1, 700, **kw)])
    main = main[(main[:, 0] >= 600) | (main[:, 1] < 305)]  # left part: cut at row 305
    flank = rows_both((520, 420), 305, 484)
    hkw = {**kw, "gate": 3, "steep": None}
    right = dc.trace(img, (490, 485), -1, 473, **hkw)[::-1]
    left = np.vstack([dc.trace(img, (448, 480), -1, 430, **hkw)[::-1][:-1], dc.trace(img, (448, 480), +1, 461, **hkw)])
    hump = dc.join(left, right)
    flank = flank[flank[:, 0] > hump[-1, 0]]
    out["cyan"] = dc.join(hump, flank, main)
    return xa, ya, out


GRAN_X_TICKS = [60.5, 78.5, 96, 114, 132, 150, 168, 185.5, 203.5, 221.5, 239, 257, 275, 293, 311, 328.5, 346.5,
                364.5, 382.5, 400, 418, 436, 454, 471.5, 489.5, 507.5]


def granularity(img):
    """Diffuse rms granularity graph: solid R/G/B density curves (left axis) and dotted
    R/G/B grain curves (right axis, log sigma D) against log *relative* exposure."""
    xa = Axis(GRAN_X_TICKS, np.round(np.arange(0, 5.01, 0.2), 1).tolist())
    ya = Axis([60, 209, 357.5, 506.5], [3, 2, 1, 0])
    ga = Axis([506.5, 464, 439.5, 421.5, 408.5, 397, 387.5, 379.5, 372.5, 365.5, 323.5, 298.5, 281.5, 267.5, 225.5],
              [.001, .002, .003, .004, .005, .006, .007, .008, .009, .01, .02, .03, .04, .05, .1], log=True)
    solid, rest = dc.split_by_component_size(img, 100)  # curves and frame vs. letters and dots
    letters, _ = dc.split_by_component_size(rest, 20)  # letters are 45-66 px, dots <= 10 px
    dens = dc.trace_family(solid, 300, [233.5, 274, 355.5], 63, 505, region=(63, 62, 506, 505), gate=5)
    # grain: dots only (components <= 10 px), joined along x. Where a dotted curve runs
    # into a solid line its dots merge with the line's component, so the tracker coasts.
    _, dots = dc.split_by_component_size(rest, 20)
    joined = dc.close_horizontal(dots, 4)
    # the curves stop at 497 px: at the right axis R and G converge and the tracker can swap
    grain = dc.trace_family(joined, 80, [304, 383.5, 403.5], 63, 497, region=(63, 240, 506, 480), gate=4,
                            max_miss=60)
    # Between ~0.95 and ~1.5 log rel. E Kodak drew the green grain dots along the upper
    # edge of the blue density line, merged with it. There the grain curve is the top edge
    # of that merged ink plus 1 px (half a dot's height).
    ink = img < dc.DARK
    g, b = grain[1], dens[0]
    # Other gaps (where the dots cross a solid line) are short and left to the linear
    # interpolation in resample.
    lo, hi = xa.to_pixel(1.15), xa.to_pixel(1.45)
    gaps = np.where(np.diff(g[:, 0]) > 3)[0]
    for i in gaps[::-1]:
        x0, x1 = g[i, 0], g[i + 1, 0]
        if x1 < lo or x0 > hi:
            continue
        fill = []
        for x, yb in b[(b[:, 0] > x0) & (b[:, 0] < min(x1, hi))]:  # dots leave the line at ~1.45
            y = int(round(yb))
            while ink[y - 1, int(x)]:
                y -= 1
            fill.append((x, y + 1.0))
        g = np.vstack([g[:i + 1], np.array(fill).reshape(-1, 2), g[i + 1:]])
    grain[1] = g
    return xa, ya, ga, dict(zip("BGR", dens)), dict(zip("BGR", grain))


DYE_LABELS = [(94, 114, 110, 457), (221, 238, 121, 276), (277, 294, 129, 193), (275, 296, 245, 328),
              (274, 295, 472, 522), (519, 540, 448, 609)]  # (y0, y1, x0, x1) of text, blanked before tracing


def dye(img):
    """Spectral dye densities: C/M/Y peak-normalized, midscale neutral, minimum density
    (dashed). Curves cross repeatedly; each is traced alone, column by column, from a
    seed where it is isolated, with a narrow gate and slope prediction."""
    xa = Axis([96, 166.5, 237.5, 308, 379, 449.5, 520.5, 591, 662], list(range(400, 801, 50)))
    ya = Axis([79, 135.5, 192.5, 249, 305.5, 362.5, 418.5, 475.5, 532, 588.5, 645],
              np.round(np.arange(1.8, -0.21, -0.2), 1).tolist())
    clean = img.copy()
    for y0, y1, x0, x1 in DYE_LABELS:
        clean[y0:y1, x0:x1] = 255
    kw = dict(gate=4, region=(98, 81, 661, 643))

    def both(seed, x0=97, x1=661):
        return np.vstack([dc.trace_crossing(clean, seed, -1, x0, **kw)[::-1][:-1],
                          dc.trace_crossing(clean, seed, +1, x1, **kw)])

    out = {}
    for name, seed in [("yellow", (166, 305)), ("magenta", (300, 309)), ("cyan", (520, 313))]:
        out[name] = both(seed)
    # cyan touches the midscale neutral at 598-624 px (~740-760 nm) and the two lines
    # part again; the column trace leaves on the lower (neutral) branch. Cyan is the upper
    # line before the touch and stays the upper one after it: beyond 700 nm only the cyan
    # dye absorbs, so the neutral stays roughly proportional to cyan and below it. The
    # upper branch is traced on its own and the touch is bridged by interpolation.
    upper = both((640, 514), 625, 661)
    out["cyan"] = dc.join(out["cyan"][out["cyan"][:, 0] < 598], upper)
    # minimum density (dashed): it crosses every other curve and bends at several of the
    # crossings, so it is traced in pieces from four seeds and the pieces are joined.
    # The left end stops at 105 px (403 nm): the axis tick marks inside the frame touch it.
    pieces = [both((106, 407), 105, 125), both((140, 353), 97, 345), both((305, 439), 250, 345),
              both((600, 560), 300, 661)]
    out["minimum"] = dc.join(*pieces)
    # midscale neutral: it runs into the cyan curve at a shallow angle near 640-660 nm and
    # the two lines overlap for ~30 px, so it is traced from both sides of the overlap and
    # bridged there by interpolation
    a = dc.trace_crossing(clean, (300, 194), -1, 97, **kw)[::-1][:-1]
    a = np.vstack([a, dc.trace_crossing(clean, (300, 194), +1, 440, **kw)])
    b = both((560, 385), 445, 661)
    out["midscale_neutral"] = dc.join(a, b[b[:, 0] > a[-1, 0]])
    return xa, ya, out


# --------------------------------------------------------------------------- main


def resample(x, y, grid):
    """dc.resample without grid points that would duplicate a traced end in the CSV."""
    return dc.resample(x, y, grid, end_frac=0.25)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", type=Path, default=REPO / "datasheets/VISION3_5219_7219_Technical-data.pdf")
    ap.add_argument("--out", type=Path, default=REPO / "data/vision3_5219")
    ap.add_argument("--debug", type=Path, default=REPO / "out/step9/5219",
                    help="where to cache graph images and raw traces for the overlay check (gitignored)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.debug.mkdir(parents=True, exist_ok=True)
    imgs = dc.extract_graphs(args.pdf, GRAPHS)
    for name, im in imgs.items():
        np.save(args.debug / f"{name}.npy", im)
    traces = {}

    def write(name, lines, columns, rows):
        with open(args.out / name, "w") as f:
            f.write(header(lines))
            f.write(",".join(columns) + "\n")
            for r in rows:
                f.write(",".join(r) + "\n")

    # --- characteristic curves
    xa, ya, curves = sensitometry(imgs["sensitometry"])
    grid = np.round(np.arange(-4.0, 1.0 + 1e-9, 0.02), 4)
    rows = []
    for layer in "RGB":
        pts = curves[layer]
        traces[f"sensitometry_{layer}"] = pts
        gx, gy = resample(xa.to_value(pts[:, 0]), ya.to_value(pts[:, 1]), grid)
        rows += [(layer, f"{a:.3f}", f"{b:.4f}") for a, b in zip(gx, gy)]
    write("characteristic_curves.csv", [
        "graph: 'Sensitometric Curves', page 3 (bottom right)",
        "exposure: 3200 K tungsten, 1/50 s; processing: ECN-2; densitometry: 'ECN-2' (Status M)",
        "density includes the film base and the coloured-coupler mask (no D-min subtracted)",
        "log_exposure: log10(lux-seconds), top axis of the graph",
        f"x axis: {xa.describe()}",
        "  the top axis ticks are unevenly drawn (the camera-stop ticks below are even); interior",
        "  ticks sit up to 6 px (0.05 log E) off the straight line through the frame-edge ticks",
        f"y axis: {ya.describe()}",
        "precision: 1 px = 0.0088 log E = 0.0053 D",
    ], ["layer", "log_exposure_lux_s", "density"], rows)

    # --- granularity
    xa, ya, ga, dens, grain = granularity(imgs["granularity"])
    grid = np.round(np.arange(0.0, 5.0 + 1e-9, 0.02), 4)
    rows = []
    for layer in "RGB":
        traces[f"granularity_density_{layer}"] = dens[layer]
        traces[f"granularity_grain_{layer}"] = grain[layer]
        gx, gy = resample(xa.to_value(dens[layer][:, 0]), ya.to_value(dens[layer][:, 1]), grid)
        rows += [(layer, "density", f"{a:.3f}", f"{b:.4f}") for a, b in zip(gx, gy)]
        gx, gy = resample(xa.to_value(grain[layer][:, 0]), ga.to_value(grain[layer][:, 1]), grid)
        rows += [(layer, "sigma_d", f"{a:.3f}", f"{b:.5f}") for a, b in zip(gx, gy)]
    write("rms_granularity.csv", [
        "graph: 'Diffuse rms Granularity Curves', page 3 (top right)",
        "processing: ECN-2; read with a microdensitometer, 48 um aperture (page 3 text)",
        "Kodak: 'granularity based on modified measuring techniques'; sensitometric and diffuse rms",
        "  granularity curves were produced on different equipment, so the density curves here differ",
        "  slightly from characteristic_curves.csv",
        "log_relative_exposure: the graph's own relative axis (0-5); align to lux-s via the density curves",
        "quantity 'density': left axis; quantity 'sigma_d': right axis, rms granularity = 1000 x sigma_d",
        f"x axis: {xa.describe()}",
        f"density axis: {ya.describe()}",
        f"sigma_d axis: {ga.describe()}",
        "grain curves are dotted; dots were separated from the solid lines by component size",
        "  (scripts/digitize_5219.py). Between ~0.95 and ~1.5 log rel. E the green grain dots are",
        "  drawn along the upper edge of the blue density line; there sigma_d is that ink edge + 1 px.",
        "  The grain curves stop at 4.88 (the R and G curves converge at the right axis)",
        "precision: 1 px = 0.011 log rel. E, 0.0067 D, 0.0071 decade in sigma_d (1.6%)",
    ], ["layer", "quantity", "log_relative_exposure", "value"], rows)

    # --- MTF
    xa, ya, curves = mtf(imgs["mtf"])
    lg = np.round(np.arange(0.0, np.log10(200) + 1e-9, 0.02), 4)
    rows = []
    for layer in "RGB":
        pts = curves[layer]
        traces[f"mtf_{layer}"] = pts
        gx, gy = resample(np.log10(xa.to_value(pts[:, 0])), ya.to_value(pts[:, 1]), lg)
        rows += [(layer, f"{10**a:.3f}", f"{b:.2f}") for a, b in zip(gx, gy)]
    write("mtf.csv", [
        "graph: 'Modulation-Transfer Function Curves', page 3 (left)",
        "exposure: 3200 K tungsten; processing: ECN-2; densitometry: Status M",
        f"x axis: {xa.describe()}",
        f"y axis: {ya.describe()}",
        "gridlines repainted from neighbouring pixels before tracing; R and G overlap below ~20 c/mm",
        "  (one dark band), where they are split by line width and agree within ~1 px",
        "precision: 1 px = 0.0045 decade in frequency, 0.0049 decade in response (~1.1%)",
    ], ["layer", "frequency_cycles_per_mm", "response_percent"], rows)

    # --- spectral sensitivity
    xa, ya, curves = spectral(imgs["spectral"])
    wl = np.arange(250.0, 751.0, 2.0)
    rows = []
    for layer in ("yellow", "magenta", "cyan"):
        pts = curves[layer]
        traces[f"spectral_{layer}"] = pts
        gx, gy = resample(xa.to_value(pts[:, 0]), ya.to_value(pts[:, 1]), wl)
        rows += [(f"{layer}_forming", f"{a:.1f}", f"{b:.4f}") for a, b in zip(gx, gy)]
    write("spectral_sensitivity.csv", [
        "graph: 'Spectral Sensitivity Curves', page 4 (left)",
        "effective exposure: 1/25 s; processing: ECN-2; densitometry: Status M; density: 0.2 above D-min",
        "log_sensitivity = log10(1 / exposure in erg/cm^2 required to produce the specified density)",
        "layer: yellow_forming (blue-sensitive), magenta_forming (green), cyan_forming (red)",
        f"x axis: {xa.describe()}",
        f"y axis: {ya.describe()}",
        "steep flanks were traced row by row through their crossings (gridlines removed first);",
        "  magenta's long-wave flank crosses cyan's at a shallow angle near 594 nm and is",
        "  interpolated over ~3 nm there. Yellow's tip at ~528 nm ends on cyan's small hump,",
        "  so yellow stops at log sensitivity ~0.73 and cyan's hump top (x 462-472 px) is interpolated",
        "precision: 1 px = 0.78 nm, 0.0083 log sensitivity; on the steep flanks a 1 px error in x",
        "  is up to ~0.04 in log sensitivity",
        "sampled every 2 nm over each traced range only",
    ], ["layer", "wavelength_nm", "log_sensitivity"], rows)

    # --- spectral dye density
    xa, ya, curves = dye(imgs["dye"])
    wl = np.arange(400.0, 801.0, 2.0)
    rows = []
    for name in ("yellow", "magenta", "cyan", "midscale_neutral", "minimum"):
        pts = curves[name]
        traces[f"dye_{name}"] = pts
        gx, gy = resample(xa.to_value(pts[:, 0]), ya.to_value(pts[:, 1]), wl)
        rows += [(name, f"{a:.1f}", f"{b:.4f}") for a, b in zip(gx, gy)]
    write("spectral_dye_density.csv", [
        "graph: 'Spectral Dye Density Curves', page 4 (right)",
        "processing: ECN-2; yellow, magenta and cyan are peak-normalized (Kodak's note) and net of D-min",
        "curve: yellow, magenta, cyan (single dyes, peak = 1.0), midscale_neutral, minimum (D-min, dashed)",
        "midscale_neutral and minimum are total densities (D-min included): the neutral = 0.975 x minimum",
        "  + 0.80 Y + 0.72 M + 0.75 C within 0.013 D rms, and its Status M densities (1.575 / 1.337 / 0.851",
        "  B/G/R) lie on the characteristic curves at one log E, -1.61 +- 0.02 (checked in Step 11)",
        f"x axis: {xa.describe()}",
        f"y axis: {ya.describe()}",
        "curves cross repeatedly; each was traced alone through the crossings (straight-line",
        "  prediction, merged runs coasted over). Left of the magenta/cyan crossing at ~455 nm the",
        "  assignment follows slope continuity: magenta dips slightly below zero at ~445 nm (consistent",
        "  with its yellow-coloured coupler being consumed), cyan is ~0.2 at 400 nm",
        "midscale_neutral overlaps cyan at ~640-660 nm (interpolated there); the two touch again at ~740-760 nm,",
        "  where cyan is assigned the upper branch (interpolated across the touch); minimum starts at 403 nm",
        "  (the axis ticks inside the frame touch it) and ends at 795 nm",
        "precision: 1 px = 0.71 nm, 0.0035 density",
        "sampled every 2 nm over each traced range only",
    ], ["curve", "wavelength_nm", "density"], rows)

    np.savez(args.debug / "traces.npz", **traces)


if __name__ == "__main__":
    main()
