"""Digitize the graphs in the KODAK VISION Color Print Film 2383/3383 datasheet into CSV.

Source: KODAK Publication H-1-2383, "KODAK VISION Color Print Film 2383 / 3383,
Technical Data", March 2022 (revised 3-22).

The graphs are embedded raster images, smaller than in the camera-film sheets
(~400-525 px); see scripts/digitize_common.py for the method. Curve labels printed next
to the curves are removed by connected-component size before tracing.

Usage:
    python scripts/digitize_2383.py [--pdf datasheets/KODAK-VISION-Color-Print-Film-2383-3383-data-sheet.pdf]
                                    [--out data/vision_2383] [--debug out/step9/2383]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import digitize_common as dc  # noqa: E402
from digitize_common import REPO, Axis  # noqa: E402

SOURCE = ('KODAK Publication H-1-2383, "KODAK VISION Color Print Film 2383 / 3383", '
          'March 2022 (revised 3-22)')

# (page index, image xref, expected width x height) in the March 2022 PDF
GRAPHS = {
    "sensitometry": (3, 15, (490, 496)),
    "mtf": (3, 17, (525, 488)),
    "granularity": (3, 18, (412, 402)),
    "spectral": (4, 23, (428, 397)),
    "dye": (4, 24, (401, 390)),
}


def header(lines: list[str]) -> str:
    return dc.header(SOURCE, "scripts/digitize_2383.py", lines)


def no_letters(img, min_solid=120):
    """The image with small ink components (letters, digits) removed."""
    solid, _ = dc.split_by_component_size(img, min_solid)
    return solid


# --------------------------------------------------------------------------- graphs


def sensitometry(img):
    """R/G/B characteristic curves (Status A). The three curves share the base in the toe
    and the plateau at D ~4.1; there they are split by line width."""
    xa = Axis([69.5, 133.5, 197.5, 325.5, 389.5, 453.5], [-3, -2, -1, 1, 2, 3])
    ya = Axis([438.5, 374.5, 310.5, 246.5, 182, 118, 54], [0, 1, 2, 3, 4, 5, 6])
    clean = no_letters(img)
    tracks = dc.trace_family(clean, 330, [204, 275, 359.5], 72, 451, region=(71, 56, 452, 437), gate=5)
    # The curves start at different exposures: B at x 199 (just right of the log E -1 tick,
    # which touches it), G at 217 and R at 236, both drawn just above the frame line. Left
    # of its start the tracker jumps onto the line above, so each curve is cut there.
    starts = dict(B=199, G=217, R=236)
    out = {}
    for name, t in zip("BGR", tracks):
        t = t[t[:, 0] >= starts[name]]
        # the log E 0 tick (x 261.5, rows 427-437) touches the G and R toes: drop the
        # columns it touches and let resample interpolate across
        out[name] = t[~((np.abs(t[:, 0] - 261.5) < 2.5) & (t[:, 1] > 426))]
    return xa, ya, out


MTF_ROWS = (81, 82, 122, 123, 144, 145, 164, 165, 194, 195, 196, 219, 220, 260, 261, 262, 281, 282, 283, 302, 303,
            332, 333, 334, 357, 358, 398, 399)
MTF_COLS = (77, 78, 79, 123, 124, 125, 149, 150, 151, 168, 169, 170, 183, 184, 185, 229, 230, 274, 275, 276, 334, 335,
            336, 380, 381, 425, 426, 427, 497, 498, 499)


def mtf(img):
    xa = Axis([78, 124, 150, 169, 184, 229.5, 275, 301.5, 320.5, 335, 380.5, 426, 452.5, 471.5, 486, 498],
              [1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 100, 200, 300, 400, 500, 600], log=True)
    ya = Axis([81.5, 122.5, 144.5, 164.5, 195, 219.5, 261, 282, 302.5, 333, 357.5, 398.5],
              [200, 100, 70, 50, 30, 20, 10, 7, 5, 3, 2, 1], log=True)
    clean = no_letters(dc.remove_grid(img, MTF_ROWS, MTF_COLS))
    tracks = dc.trace_family(clean, 340, [136.5, 150.5, 182], 120, 380, region=(80, 84, 496, 330), gate=4)
    return xa, ya, dict(zip("GRB", tracks))


def granularity(img):
    """Diffuse rms granularity graph (Status A): density curves (left axis) and grain
    curves (right axis, log sigma D), all solid lines, against log exposure (lux-s).

    Density: the three curves are separate in the toe (traced in columns) but within
    1-3 px of each other on the steep part, where they form two bands: B is the left
    band and R the right one, and G is merged with B below row 155 (D ~2.4) and with R
    above it (the band holding G is the wider run, 3 px against 1-2 px).
    Grain: R and G run 2-3 px apart with a grey pixel between them, so they are traced
    on a copy binarised at grey level 100 (at the default threshold the lines merge)."""
    xa = Axis([36.5, 139, 241.5, 344.5], [0, 1, 2, 3])
    ya = Axis([345.5, 268.5, 191.5, 114.5, 37.5], [0, 1, 2, 3, 4])
    # right axis: tick at .010 is the long line at 273.5; some ticks sit ~1.5-2 px off a
    # log scale, so this is a least-squares fit (residual recorded)
    ga = Axis([346.5, 324.5, 311.5, 304, 297.5, 286.5, 281.5, 273.5, 253, 240.5, 231, 224.5, 200.5],
              [.001, .002, .003, .004, .005, .007, .008, .010, .020, .030, .040, .050, .100], log=True)
    clean = no_letters(img, 60)
    hard = np.where(img < 100, 0, 255).astype(img.dtype)
    kw = dict(gate=3, region=(39, 40, 238, 344))

    def cols(im, seed, x0, x1):
        return np.vstack([dc.trace_crossing(im, seed, -1, x0, **kw)[::-1][:-1],
                          dc.trace_crossing(im, seed, +1, x1, **kw)])

    def rows(seed, y0, y1):
        return np.vstack([dc.trace_crossing_rows(clean, seed, -1, y0, **kw)[::-1][:-1],
                          dc.trace_crossing_rows(clean, seed, +1, y1, **kw)])

    # steep part (rows < 314), row by row. The left band crosses two grain curves at
    # (178, 275), where the tracer swaps lines, so it is traced above (to row 270) and
    # below (from row 280) that crossing and bridged by interpolation.
    left = dc.join(rows((203, 200), 92, 270), rows((162, 302), 280, 313))
    right = rows((207, 200), 98, 313)
    steep = {"B": left, "R": right, "G": dc.join(left[left[:, 1] > 155], right[right[:, 1] <= 155])}
    # toe (rows >= 314): three separate lines, column by column. Left of x ~100 they
    # converge on one line at D ~0.06 and run into the solid bar at x 37-54.
    dens = {}
    for name, y in (("B", 328), ("G", 331), ("R", 334)):
        toe = cols(clean, (130, y), 39, 175)
        dens[name] = dc.join(toe[toe[:, 1] >= 314], steep[name])
    # grain. Near x 80 the R curve (dipping to row 322 at x 65) crosses the flat G curve
    # (row 318); slope continuity on both sides assigns the dip to R. R's dip is traced
    # from its own seed and the crossing (x 77-87) is bridged by interpolation. R and G
    # start at x 55, where they leave the solid bar at x 37-54 (both lines inside it).
    r_right = cols(hard, (150, 291), 88, 237)
    r_dip = cols(hard, (65, 322), 55, 76)
    g = cols(hard, (150, 296), 55, 237)
    grain = {"B": cols(hard, (150, 239), 39, 237), "R": dc.join(r_dip, r_right), "G": g}
    return xa, ya, ga, dens, grain


SPEC_ROWS = (39, 40, 103, 166, 167, 229, 230, 292, 293)
SPEC_COLS = (58, 59, 91, 92, 125, 126, 158, 159, 192, 225, 226, 258, 259, 292, 293, 325, 326, 359, 360, 392, 393)


def spectral(img):
    """Spectral sensitivity of the three layers (log10 of 1 / (erg/cm^2) for D = 1.0).
    Steep flanks are traced row by row. Two short near-vertical lines at ~375-405 nm are
    the intrinsic blue sensitivity of the green- and red-sensitive layers; the graph
    doesn't label them, so they are recorded as unassigned short-wave tails."""
    xa = Axis([58.5, 91.5, 125.5, 158.5, 192, 225.5, 258.5, 292.5, 325.5, 359.5, 392.5], list(range(250, 751, 50)))
    ya = Axis([39.5, 103, 166.5, 229.5, 292.5], [1, 0, -1, -2, -3])
    clean = no_letters(dc.remove_grid(img, SPEC_ROWS, SPEC_COLS), 80)
    kw = dict(gate=3, region=(60, 41, 391, 292))

    def cols(seed, x0, x1):
        return np.vstack([dc.trace_crossing(clean, seed, -1, x0, **kw)[::-1][:-1],
                          dc.trace_crossing(clean, seed, +1, x1, **kw)])

    def rows(seed, y0, y1):
        return np.vstack([dc.trace_crossing_rows(clean, seed, -1, y0, **kw)[::-1][:-1],
                          dc.trace_crossing_rows(clean, seed, +1, y1, **kw)])

    out = {}
    top = cols((200, 64), 128, 214)
    flank = rows((217, 150), 70, 214)
    # below ~-1.7 the flank runs along the 500 nm gridline for ~25 px (interpolated there)
    low = rows((229, 260), 238, 291)
    out["yellow_forming"] = dc.join(top, flank[flank[:, 0] > top[-1, 0]], low)
    body = cols((240, 160), 190, 272)
    flank = rows((276, 200), 115, 291)
    out["magenta_forming"] = dc.join(body, flank[flank[:, 0] > body[-1, 0]])
    # cyan's rise from -3 to ~-2.5 at ~585 nm crosses magenta's fall within 3 px; cyan
    # starts where the two lines separate
    body = cols((340, 191), 286, 366)
    left = rows((283, 260), 230, 291)
    right = rows((369, 200), 180, 291)
    out["cyan_forming"] = dc.join(left[left[:, 0] < body[0, 0]], body, right[right[:, 0] > body[-1, 0]])
    # the two tails are one line above ~-1.0 (375-385 nm) and fork below it
    ta, tb = rows((148, 200), 140, 291), rows((154, 200), 140, 291)
    out["short_wave_tail_a"] = dc.join(tb[tb[:, 1] < ta[:, 1].min()], ta)
    out["short_wave_tail_b"] = tb
    return xa, ya, out


def dye(img):
    """Spectral dye densities: yellow, magenta, cyan (normalized so that together they
    form a visual neutral of 1.0 under a xenon-arc viewing illuminant) and that visual
    neutral. Each curve is traced alone through the crossings from its peak."""
    xa = Axis([63.5, 94.5, 124.5, 155.5, 186.5, 217, 247.5, 278.5, 309.5, 339.5, 370.5], list(range(250, 751, 50)))
    ya = Axis([343, 299.5, 255.5, 211.5, 167.5, 123.5, 79.5, 35.5], np.round(np.arange(0, 1.41, 0.2), 1).tolist())
    clean = no_letters(img, 60)
    kw = dict(gate=3, region=(66, 38, 371, 342))

    def both(seed, x0=66, x1=370):
        return np.vstack([dc.trace_crossing(clean, seed, -1, x0, **kw)[::-1][:-1],
                          dc.trace_crossing(clean, seed, +1, x1, **kw)])

    def rows(seed, y0, y1):
        return np.vstack([dc.trace_crossing_rows(clean, seed, -1, y0, **kw)[::-1][:-1],
                          dc.trace_crossing_rows(clean, seed, +1, y1, **kw)])

    # magenta and cyan continue left into their small blue-region absorptions (magenta: the
    # lowest curve, bump at ~430 nm; cyan: the hump at ~395 nm), followed by continuity
    out = {"cyan": both((320, 105))}
    # yellow: peak and long-wave side in columns, the steep flanks row by row,
    # and the dip at ~375 nm in columns
    top = both((184, 165), 175, 370)
    flank = rows((168, 200), 168, 296)
    dip = both((140, 301), 125, 152)
    # the steep part of the long-wave side (rows 205-320) also goes row by row: in columns it
    # stalls on the merged run where it crosses magenta (~495 nm)
    flank2 = rows((209, 248), 205, 320)
    top = top[(top[:, 0] < flank2[:, 0].min()) | (top[:, 0] > flank2[:, 0].max())]
    out["yellow"] = dc.join(dip[dip[:, 0] < flank[:, 0].min()], flank, top[top[:, 0] > flank[:, 0].max()], flank2)
    # magenta: from the peak leftwards in columns; the steep long-wave flank row by row
    left = dc.trace_crossing(clean, (243, 150), -1, 66, **kw)[::-1]
    flank = rows((258, 200), 158, 330)
    tail = dc.trace_crossing(clean, (int(flank[-1, 0]), int(round(flank[-1, 1]))), +1, 370, **kw)
    out["magenta"] = dc.join(left, flank[flank[:, 0] > left[-1, 0]], tail[tail[:, 0] > flank[:, 0].max()])
    # visual neutral: the steep dip at ~390 nm and the rise to its start at 350 nm are
    # traced separately (row by row for the rise)
    main = both((290, 120), 160, 370)
    dip = both((145, 181), 136, 170)
    rise = rows((132, 130), 88, 172)
    out["visual_neutral"] = dc.join(rise[rise[:, 0] < dip[0, 0]], dip, main[main[:, 0] > dip[-1, 0]])
    return xa, ya, out


# --------------------------------------------------------------------------- main


def resample(x, y, grid):
    """dc.resample without grid points that would duplicate a traced end in the CSV."""
    return dc.resample(x, y, grid, end_frac=0.25)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", type=Path, default=REPO / "datasheets/KODAK-VISION-Color-Print-Film-2383-3383-data-sheet.pdf")
    ap.add_argument("--out", type=Path, default=REPO / "data/vision_2383")
    ap.add_argument("--debug", type=Path, default=REPO / "out/step9/2383",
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
    grid = np.round(np.arange(-3.0, 3.0 + 1e-9, 0.02), 4)
    rows = []
    for layer in "RGB":
        pts = curves[layer]
        traces[f"sensitometry_{layer}"] = pts
        gx, gy = resample(xa.to_value(pts[:, 0]), ya.to_value(pts[:, 1]), grid)
        rows += [(layer, f"{a:.3f}", f"{b:.4f}") for a, b in zip(gx, gy)]
    write("characteristic_curves.csv", [
        "graph: 'Sensitometric Curves', page 4 (top left)",
        "exposure: 1/500 s tungsten plus KODAK Heat Absorbing Glass No. 2043 (plus Series 1700 filter)",
        "processing: ECP-2D; densitometry: Status A; density includes base (D-min not subtracted)",
        f"x axis: {xa.describe()}",
        f"y axis: {ya.describe()}",
        "the curves start at different exposures (B at log E -0.98, G -0.69, R -0.39), the G and R",
        "  toes drawn 2-4 px above the frame line; G and R overlap there and B, G, R share the",
        "  plateau at D ~4.1, where they are split by line width",
        "precision: 1 px = 0.016 log E = 0.016 D",
    ], ["layer", "log_exposure_lux_s", "density"], rows)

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
        "graph: 'Modulation-Transfer Function Curves', page 4 (bottom left)",
        "exposure: tungsten 3200 K; processing: ECP-2D; densitometry: Status A; 35% modulation target",
        f"x axis: {xa.describe()}",
        f"y axis: {ya.describe()}",
        "gridlines repainted before tracing; below ~20 c/mm the three curves overlap in one band and",
        "  are split by line width (order G, R, B from the top assumed, as at higher frequencies);",
        "  there each curve is uncertain by ~2 px (~4% in response) and the curves cross each other",
        "  by up to that much",
        "precision: 1 px = 0.0073 decade in frequency, 0.0072 decade in response (~1.7%)",
    ], ["layer", "frequency_cycles_per_mm", "response_percent"], rows)

    # --- granularity
    xa, ya, ga, dens, grain = granularity(imgs["granularity"])
    grid = np.round(np.arange(0.0, 3.0 + 1e-9, 0.02), 4)
    rows = []
    for layer in "RGB":
        d = dens[layer]
        traces[f"granularity_density_{layer}"] = d
        traces[f"granularity_grain_{layer}"] = grain[layer]
        gx, gy = resample(xa.to_value(d[:, 0]), ya.to_value(d[:, 1]), grid)
        rows += [(layer, "density", f"{a:.3f}", f"{b:.4f}") for a, b in zip(gx, gy)]
        gx, gy = resample(xa.to_value(grain[layer][:, 0]), ga.to_value(grain[layer][:, 1]), grid)
        rows += [(layer, "sigma_d", f"{a:.3f}", f"{b:.5f}") for a, b in zip(gx, gy)]
    write("rms_granularity.csv", [
        "graph: 'Diffuse rms Granularity Curves', page 4 (top right)",
        "processing: ECP-2D; densitometry: Status A; aperture not stated on this sheet",
        "Kodak: 'granularity based on modified measuring techniques'; sensitometric and diffuse rms",
        "  granularity curves are produced on different equipment",
        "quantity 'density': left axis; quantity 'sigma_d': right axis, rms granularity = 1000 x sigma_d",
        f"x axis (log10 lux-s): {xa.describe()}",
        f"density axis: {ya.describe()}",
        f"sigma_d axis: {ga.describe()}",
        "  (the axis is labelled 100, .050 ... .001; '100' read as 0.100. Several ticks sit 1.5-2 px",
        "  off a log scale)",
        "density: the three curves are separate in the toe, converge at D ~0.06 below log E ~0.6, and",
        "  on the steep part lie within 1-3 px (0.013-0.04 D) of each other in two bands: B = left band,",
        "  R = right band, G merged with B below D ~2.4 and with R above (by run width); both bands are",
        "  interpolated across a grain-curve crossing near log E 1.4",
        "grain: R and G are 2-3 px apart; near log E 0.4 R (dipping to 0.0025) crosses the flat G curve",
        "  (assigned by slope continuity, interpolated over 0.1 log E at the crossing)",
        "the curves start at thick bars (x < 55 px); B grain and the density toes are traced into them",
        "  (single lines there), R and G grain start at log E 0.18",
        "sampled every 0.02 log E; the near-vertical top ends of the density curves (above D ~3.1)",
        "  are averaged within a pixel column, so they read up to 0.1 D low there",
        "precision: 1 px = 0.0097 log E, 0.013 D, 0.0137 decade in sigma_d (3%)",
    ], ["layer", "quantity", "log_exposure_lux_s", "value"], rows)

    # --- spectral sensitivity
    xa, ya, curves = spectral(imgs["spectral"])
    wl = np.arange(250.0, 751.0, 2.0)
    rows = []
    for name in ("yellow_forming", "magenta_forming", "cyan_forming", "short_wave_tail_a", "short_wave_tail_b"):
        pts = curves[name]
        traces[f"spectral_{name}"] = pts
        gx, gy = resample(xa.to_value(pts[:, 0]), ya.to_value(pts[:, 1]), wl)
        rows += [(name, f"{a:.1f}", f"{b:.4f}") for a, b in zip(gx, gy)]
    write("spectral_sensitivity.csv", [
        "graph: 'Spectral Sensitivity Curves', page 5 (left)",
        "exposure: tungsten, 1/50 s; processing: ECP-2D; density: 1.0",
        "log_sensitivity = log10(1 / exposure in erg/cm^2 required to produce the specified density)",
        "layer: yellow_forming (blue), magenta_forming (green), cyan_forming (red);",
        "  short_wave_tail_a/b: two unlabelled near-vertical lines at ~375-400 nm (one line above -1.0,",
        "  forking below), most likely the intrinsic blue sensitivity of the green- and red-sensitive",
        "  layers; which is which is not stated",
        f"x axis: {xa.describe()}",
        f"y axis: {ya.describe()}",
        "the graph floor is -3.0. Steep flanks were traced row by row. magenta starts at ~450 nm where",
        "  it leaves the 450 nm gridline; yellow's flank runs along the 500 nm gridline between ~-1.7",
        "  and ~-2.1 (interpolated); cyan's rise below ~-2.5 crosses magenta's fall and is not traced",
        "precision: 1 px = 1.5 nm, 0.016 log sensitivity",
    ], ["layer", "wavelength_nm", "log_sensitivity"], rows)

    # --- spectral dye density
    xa, ya, curves = dye(imgs["dye"])
    wl = np.arange(350.0, 751.0, 2.0)
    rows = []
    for name in ("yellow", "magenta", "cyan", "visual_neutral"):
        pts = curves[name]
        traces[f"dye_{name}"] = pts
        gx, gy = resample(xa.to_value(pts[:, 0]), ya.to_value(pts[:, 1]), wl)
        rows += [(name, f"{a:.1f}", f"{b:.4f}") for a, b in zip(gx, gy)]
    write("spectral_dye_density.csv", [
        "graph: 'Spectral Dye Density Curves', page 5 (right)",
        "processing: CP-2D (as printed on the graph); dyes normalized to form a visual neutral density",
        "  of 1.0 for a xenon-arc viewing illuminant (the C/M/Y curves are the amounts of each dye in",
        "  that neutral, not peak-normalized)",
        f"x axis: {xa.describe()}",
        "  (the printed x labels are spaced more tightly than the ticks and don't line up with them;",
        "  the calibration uses the ticks, which span the frame)",
        f"y axis: {ya.describe()}",
        "curves cross repeatedly; each was traced alone through the crossings. Left of ~450 nm the",
        "  assignment follows continuity: cyan has a small hump at ~395 nm, magenta a small bump at",
        "  ~430 nm, yellow dips at ~375 nm",
        "precision: 1 px = 1.6 nm, 0.0045 density",
    ], ["curve", "wavelength_nm", "density"], rows)

    np.savez(args.debug / "traces.npz", **traces)
    for k, v in traces.items():
        print(f"{k:32s} {len(v):4d} pts  x {v[:, 0].min():.0f}-{v[:, 0].max():.0f}")


if __name__ == "__main__":
    main()
