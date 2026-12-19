"""Digitize the graphs in the KODAK VISION3 250D 5207/7207 datasheet into CSV.

Source: KODAK Publication H-1-5207, "KODAK VISION3 250D Color Negative Film 5207 / 7207,
Technical Data", March 2022 (revised 3-22).

Same template as the 5219 sheet (scripts/digitize_5219.py), different drawings, so every
axis is recalibrated and every curve retraced. Curve-specific handling:

* Gridlines are repainted from their neighbours (``remove_grid``) before tracing.
* The granularity graph's grain curves are dashed: dashes are separated from the solid
  density curves by component size and closed along x before tracing. Left of ~1.7 log
  rel. E the G and R grain curves run a few px apart; there each dash is a point.
* Steep flanks of the spectral sensitivity curves cross in X shapes; each flank is traced
  row by row on both sides of the crossing and the crossing is bridged by interpolation.
* The dye graph's minimum-density curve is dashed; it is the column-wise centre of its
  dashes (dashes merged into a solid curve at a crossing are skipped and interpolated).

Usage:
    python scripts/digitize_5207.py [--pdf datasheets/VISION3-250D-Technical-Data-EN.pdf]
                                    [--out data/vision3_5207] [--debug out/250d/5207]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import digitize_common as dc  # noqa: E402
from digitize_common import REPO, Axis  # noqa: E402

SOURCE = ('KODAK Publication H-1-5207, "KODAK VISION3 250D Color Negative Film 5207 / 7207", '
          'March 2022 (revised 3-22)')

# (page index, image xref, expected width x height) in the March 2022 PDF
GRAPHS = {
    "granularity": (2, 8, (587, 557)),
    "sensitometry": (2, 9, (664, 688)),
    "mtf": (2, 10, (710, 589)),
    "spectral": (3, 15, (737, 749)),
    "dye": (3, 17, (693, 754)),
}


def header(lines: list[str]) -> str:
    return dc.header(SOURCE, "scripts/digitize_5207.py", lines)


# --------------------------------------------------------------------------- graphs


def sensitometry(img):
    """R/G/B characteristic curves. Ticks are drawn inside the frame; the top log E axis
    has a tick every 0.6 log E (two camera stops)."""
    xa = Axis([90, 157.5, 225, 292.5, 360.5, 428, 495.5, 563.5, 630.5],
              np.round(np.arange(-3.7, 1.11, 0.6), 1).tolist())
    ya = Axis([639.5, 459.5, 279, 99], [0, 1, 2, 3])
    names = ["B", "G", "R"]  # top to bottom at 400 px
    tracks = dc.trace_family(img, 400, [309.5, 351.5, 448.5], 92, 629, region=(92, 101, 629, 638), gate=5)
    return xa, ya, dict(zip(names, tracks))


MTF_ROWS = (71, 72, 73, 130, 131, 132, 160, 161, 162, 189, 190, 191, 232, 233, 234, 266, 267, 268, 325, 326,
            327, 355, 356, 357, 383, 384, 385, 386, 427, 428, 429, 461, 462, 463, 520, 521, 522)
MTF_COLS = (93, 94, 95, 157, 158, 159, 195, 196, 197, 221, 222, 223, 242, 243, 244, 306, 307, 308, 371, 372,
            373, 456, 457, 458, 520, 521, 522, 584, 585, 586, 686, 687, 688)


def mtf(img):
    xa = Axis([94, 158, 196, 222, 243, 307, 372, 457, 521, 585, 687],
              [1, 2, 3, 4, 5, 10, 20, 50, 100, 200, 600], log=True)
    ya = Axis([72, 131, 161, 190, 233, 267, 326, 356, 384.5, 428, 462, 521],
              [200, 100, 70, 50, 30, 20, 10, 7, 5, 3, 2, 1], log=True)
    clean = dc.remove_grid(img, MTF_ROWS, MTF_COLS)
    names = ["B", "G", "R"]  # top to bottom at 440 px (~45 c/mm)
    region = (96, 74, 500, 400)
    tracks = dict(zip(names, dc.trace_family(clean, 440, [159, 175, 211.5], 178, 498, region=region, gate=5)))
    # the R line's last ~40 px are lost by the family tracer at the 50 c/mm gridline; that
    # tail is traced alone and joined
    r = tracks["R"]
    tail = dc.trace(img, (470, 247), +1, 498, grid_rows=MTF_ROWS, grid_cols=MTF_COLS, gate=5, steep=None,
                    region=region)
    tracks["R"] = dc.join(r[r[:, 0] < tail[0, 0]], tail)
    return xa, ya, tracks


SPEC_ROWS = (269, 380, 491)
SPEC_COLS = (164, 223, 281, 340, 399, 458, 517, 575, 634)


def spectral(img):
    """Log spectral sensitivity of the three layers. The layer labels are removed as small
    components after the gridlines are repainted. Each curve is traced in pieces: column
    passes over its shallow parts, row passes over its steep flanks."""
    xa = Axis([105, 164, 223, 281, 340, 399, 458, 517, 575, 634, 693], list(range(250, 751, 50)))
    ya = Axis([158, 269, 380, 491, 602.5], [4, 3, 2, 1, 0])
    clean, _ = dc.split_by_component_size(dc.remove_grid(img, rows=SPEC_ROWS, cols=SPEC_COLS), 100)
    kw = dict(gate=4, region=(107, 161, 692, 601))

    def cols(seed, x0, x1):
        return np.vstack([dc.trace_crossing(clean, seed, -1, x0, **kw)[::-1][:-1],
                          dc.trace_crossing(clean, seed, +1, x1, **kw)])

    def rows(seed, y0, y1):
        return np.vstack([dc.trace_crossing_rows(clean, seed, -1, y0, **kw)[::-1][:-1],
                          dc.trace_crossing_rows(clean, seed, +1, y1, **kw)])

    def split(above, below, y0, cut0, cut1, y1):
        # two flanks cross in an X between rows cut0 and cut1 (the lines merge over ~15
        # rows there): each side is traced from its own seed, the gap is interpolated
        return dc.join(rows(above, y0, cut0), rows(below, cut1, y1))

    out = {}
    out["yellow"] = dc.join(cols((330, 335), 234, 372),
                            split((379, 390), (390, 460), 344, 426, 448, 598))
    out["magenta"] = dc.join(cols((330, 563), 281, 352),
                             split((392, 420), (382, 460), 345, 426, 448, 566),
                             cols((458, 335), 440, 470),
                             split((497, 400), (505, 460), 340, 424, 446, 570))
    out["cyan"] = dc.join(split((515, 400), (496, 460), 350, 424, 446, 600),
                          cols((580, 335), 535, 598),
                          rows((604, 400), 340, 590))
    # each curve is a function of wavelength; pieces overlap at their joins, where
    # resample averages duplicates
    return xa, ya, out


def centroids(mask, min_px=5):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    out = []
    for i, s in enumerate(ndimage.find_objects(lab)):
        m = lab[s] == i + 1
        if m.sum() < min_px:
            continue
        ys, xs = np.nonzero(m)
        out.append((xs.mean() + s[1].start, ys.mean() + s[0].start, int(m.sum())))
    return np.array(sorted(out))


GRAN_LABELS = [(330, 385, 378, 396), (410, 430, 380, 396), (100, 120, 455, 472), (193, 214, 472, 490),
               (70, 95, 75, 210)]


def granularity(img):
    """Diffuse rms granularity: solid R/G/B density curves (left axis) and dashed grain
    curves (right axis, log sigma D)."""
    xa = Axis([62, 151, 239.5, 328.5, 417, 506], [0, 1, 2, 3, 4, 5])
    ya = Axis([505.5, 476, 446, 417, 387, 357, 327.5, 298, 268.5, 239, 209, 179.5, 150, 120.5, 91, 61.5],
              np.round(np.arange(0, 3.01, 0.2), 1).tolist())
    ga = Axis([504.5, 463, 439, 421, 408, 397, 387, 379, 372, 365.5, 323, 299, 281.5, 268, 226],
              [.001, .002, .003, .004, .005, .006, .007, .008, .009, .01, .02, .03, .04, .05, .1], log=True)
    solid, rest = dc.split_by_component_size(img, 100)
    dens = dc.trace_family(solid, 300, [224, 285, 356.5], 64, 504, region=(64, 63, 505, 504), gate=5)
    # in-graph letters (B/G/R labels of both families, the process note) are blanked
    r = rest.copy()
    for y0, y1, x0, x1 in GRAN_LABELS:
        r[y0:y1, x0:x1] = 255
    j = dc.close_horizontal(r, 6)
    reg = (64, 240, 505, 480)
    tr = {}
    for name, seed in (("B", (342, 346)), ("G", (342, 390)), ("R", (342, 403))):
        tr[name] = dc.join(dc.trace_crossing(j, seed, -1, 64, gate=4, max_coast=40, region=reg),
                           dc.trace_crossing(j, seed, +1, 500, gate=4, max_coast=40, region=reg))
    # Left of ~215 px (1.7 log rel. E) G and R run 3-7 px apart and the column tracer
    # follows one line for both; there each dash is a point (its centroid), and dashes are
    # assigned to the upper (G) or lower (R) line. Where two dashes merge (one component of
    # ~2x the size) the centroid is used for both lines.
    cen = centroids(np.pad((rest < dc.DARK)[355:410, 64:215], ((355, img.shape[0] - 410), (64, img.shape[1] - 215))))
    upper, lower = [], []
    for x, y, n in cen:
        if x < 135:
            is_lower = y > 404.5  # the lower line is the flat one below 407 px
        else:
            # on the rising flank the two lines are ~5 px apart; the upper is ~2 px higher
            ref_up = np.interp(x, [138, 149, 159.5, 180, 202], [398, 391, 384, 370, 361.7])
            is_lower = y - ref_up > 2.0
        if n >= 27:
            upper.append((x, y))
            lower.append((x, y))
        elif is_lower:
            lower.append((x, y))
        else:
            upper.append((x, y))
    cut = 215
    tr["G"] = dc.join(np.array(upper), tr["G"][tr["G"][:, 0] > cut])
    tr["R"] = dc.join(np.array(lower), tr["R"][tr["R"][:, 0] > cut])
    # B grain left of 136 px rides on the B density line (2 px thick), so its dashes are
    # merged into the line's component. The line's centre is taken from the columns where
    # its run is exactly 2 px (no dash touching); in the other columns, the ink beyond the
    # line's two rows is the dash, and its mean row is the grain curve. The density curve
    # there is the line's centre (the tracer's run centre is pulled by the dashes).
    ink = img < dc.DARK
    pure, extra = [], []
    for x in range(66, 136):
        col = np.nonzero(ink[345:362, x])[0] + 345
        if col.size == 0:
            continue
        for rr in np.split(col, np.where(np.diff(col) > 1)[0] + 1):
            if rr.size == 2:
                pure.append((x, rr.mean()))
    pure = np.array(pure)
    for x in range(73, 136):  # left of 73 px the line bends down to the frame
        lc = np.interp(x, pure[:, 0], pure[:, 1])
        line = {int(round(lc - 0.5)), int(round(lc + 0.5))}
        col = np.nonzero(ink[345:362, x])[0] + 345
        e = [y for y in col if y not in line and abs(y - lc) <= 4]
        if e and len(col) > 2:
            extra.append((float(x), float(np.mean(e))))
    b = dens[0]
    xs = np.arange(64, 136, dtype=float)
    dens[0] = dc.join(np.column_stack([xs, np.interp(xs, pure[:, 0], pure[:, 1])]), b[b[:, 0] >= 136])
    tr["B"] = dc.join(np.array(extra), tr["B"][tr["B"][:, 0] >= 136])
    return xa, ya, ga, dict(zip("BGR", dens)), tr


DYE_LABELS = [(167, 184, 135, 290), (316, 343, 135, 320), (316, 338, 462, 510),
              (531, 552, 412, 570), (632, 652, 117, 450)]


def dashes(clean):
    """Column-wise centre of every isolated dash of the dashed minimum-density curve."""
    ink = clean < 160
    ink[:133] = ink[655:] = False
    ink[:, :107] = ink[:, 644:] = False
    lab, _ = ndimage.label(ink, np.ones((3, 3)))
    pts = []
    for i, s in enumerate(ndimage.find_objects(lab)):
        m = lab[s] == i + 1
        if m.sum() > 60 or m.sum() < 5 or (m.shape[0] <= 4 and s[1].start < 117):
            continue  # solid curves, specks, the y-axis ticks inside the frame
        ys, xs = np.nonzero(m)
        for c in np.unique(xs):
            pts.append((s[1].start + c, s[0].start + ys[xs == c].mean()))
    return np.array(sorted(pts))


def dye(img):
    """Spectral dye densities: C/M/Y peak-normalized, midscale neutral, minimum density
    (dashed). Each solid curve is traced alone through the crossings, column by column."""
    xa = Axis([105, 240, 375, 510, 645], [400, 500, 600, 700, 800])
    ya = Axis(list(range(130, 671, 54)), np.round(np.arange(1.8, -0.21, -0.2), 1).tolist())
    clean = img.copy()
    for y0, y1, x0, x1 in DYE_LABELS:
        clean[y0:y1, x0:x1] = 255
    kw = dict(gate=4, region=(107, 132, 644, 668))

    def both(seed, x0=107, x1=644):
        return np.vstack([dc.trace_crossing(clean, seed, -1, x0, **kw)[::-1][:-1],
                          dc.trace_crossing(clean, seed, +1, x1, **kw)])

    out = {name: both(seed) for name, seed in
           [("yellow", (165, 344)), ("magenta", (290, 345)), ("cyan", (488, 345)),
            ("midscale_neutral", (165, 192))]}
    # cyan touches the midscale neutral at ~576-600 px (~735-765 nm) and the lines part
    # again without crossing (the upper line is upper on both sides), so cyan keeps the
    # upper branch: it is traced on its own and the touch is bridged by interpolation
    upper = both((629, 554), 600, 644)
    c = out["cyan"]
    out["cyan"] = dc.join(c[c[:, 0] < 576], upper[upper[:, 0] > 600])
    out["minimum"] = dashes(clean)
    return xa, ya, out


# --------------------------------------------------------------------------- main


def resample(x, y, grid):
    """dc.resample without grid points that would duplicate a traced end in the CSV."""
    return dc.resample(x, y, grid, end_frac=0.25)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", type=Path, default=REPO / "datasheets/VISION3-250D-Technical-Data-EN.pdf")
    ap.add_argument("--out", type=Path, default=REPO / "data/vision3_5207")
    ap.add_argument("--debug", type=Path, default=REPO / "out/250d/5207",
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
    grid = np.round(np.arange(-3.7, 1.1 + 1e-9, 0.02), 4)
    rows = []
    for layer in "RGB":
        pts = curves[layer]
        traces[f"sensitometry_{layer}"] = pts
        gx, gy = resample(xa.to_value(pts[:, 0]), ya.to_value(pts[:, 1]), grid)
        rows += [(layer, f"{a:.3f}", f"{b:.4f}") for a, b in zip(gx, gy)]
    write("characteristic_curves.csv", [
        "graph: 'Sensitometric Curves', page 3 (bottom right)",
        "exposure: 5500 K daylight, 1/50 s; processing: ECN-2; densitometry: Status M",
        "density includes the film base and the coloured-coupler mask (no D-min subtracted)",
        "log_exposure: log10(lux-seconds), top axis of the graph",
        f"x axis: {xa.describe()}",
        f"y axis: {ya.describe()}",
        "precision: 1 px = 0.0089 log E = 0.0056 D",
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
        "grain curves are dashed; dashes were separated from the solid lines by component size and",
        "  closed along x (scripts/digitize_5207.py). Left of 1.7 log rel. E the G and R grain curves",
        "  run 3-7 px apart and each dash is one point (its centroid), assigned to the upper (G) or",
        "  lower (R) line; left of 0.8 the B grain dashes ride on the B density line, and sigma_d is",
        "  the mean row of the ink beyond the line's two rows",
        "precision: 1 px = 0.011 log rel. E, 0.0068 D, ~0.01 decade in sigma_d (2%)",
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
        "exposure: 5500 K daylight; processing: ECN-2; densitometry: Status M",
        f"x axis: {xa.describe()}",
        f"y axis: {ya.describe()}",
        "gridlines repainted from neighbouring pixels before tracing; below ~20 c/mm the three",
        "  curves run within ~2 px of each other near 100% and are told apart by continuity only",
        "unlike 5219, R is the least sharp layer here (B and G meet at ~80 c/mm)",
        "precision: 1 px = 0.0047 decade in frequency, 0.0051 decade in response (~1.2%)",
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
        "effective exposure: 0.02 s; processing: ECN-2; densitometry: Status M; density: 0.2 above D-min",
        "log_sensitivity = log10(1 / exposure in erg/cm^2 required to produce the specified density)",
        "layer: yellow_forming (blue-sensitive), magenta_forming (green), cyan_forming (red)",
        f"x axis: {xa.describe()}",
        f"y axis: {ya.describe()}",
        "gridlines repainted and the layer labels removed (as small components) before tracing;",
        "  steep flanks were traced row by row; yellow x magenta (~495 nm) and magenta x cyan (~590 nm)",
        "  cross in X shapes whose lines merge over ~20 rows, bridged there by interpolation",
        "cyan's short-wave tail below log sensitivity ~0.05 (530-545 nm, on the frame) is not traced",
        "precision: 1 px = 0.85 nm, 0.0090 log sensitivity; on the steep flanks a 1 px error in x",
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
        "processing: ECN-2 ('D-mins subtracted' in the graph); yellow, magenta and cyan are",
        "  peak-normalized (Kodak's note)",
        "curve: yellow, magenta, cyan (single dyes, peak = 1.0), midscale_neutral, minimum (D-min, dashed)",
        "whether midscale_neutral and minimum are net or total densities is checked in",
        "  data/vision3_5207/README.md (on 5219 they were total despite the same note)",
        f"x axis: {xa.describe()}",
        f"y axis: {ya.describe()}",
        "curves cross repeatedly; each solid curve was traced alone through the crossings",
        "  (straight-line prediction, merged runs coasted over). Cyan and the midscale neutral touch at",
        "  ~735-765 nm and part without crossing; cyan keeps the upper branch (interpolated across the",
        "  touch). minimum is the column-wise centre of its isolated dashes; dashes merged into a solid",
        "  curve at a crossing are skipped and interpolated",
        "precision: 1 px = 0.74 nm, 0.0037 density",
        "sampled every 2 nm over each traced range only",
    ], ["curve", "wavelength_nm", "density"], rows)

    np.savez(args.debug / "traces.npz", **traces)


if __name__ == "__main__":
    main()
