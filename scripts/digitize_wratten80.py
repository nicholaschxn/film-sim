"""Extract the KODAK WRATTEN 2 80A filter transmittance curve into CSV.

Source: Kodak, "KODAK WRATTEN 2 Optical Filter / Conversion 80 Series (Blue)", spectral
transmittance sheet (one page, PDF created 2008-11-04), published at
https://www.kodak.com/content/products-brochures/Film/Color-Conversion-Filters-W2-80-series.pdf
Download it to datasheets/ (gitignored) to regenerate the CSV.

The sheet is an Excel chart printed to PDF through a PostScript driver, on a page rotated
by 90 degrees. Unlike the 85-series sheet, the curves are not polylines through the data
points: the solid 80A line is one stroked path at the driver's device resolution
(0.24 pt = 1/300 inch steps, i.e. 0.13 nm and 0.006 density), and the dashed 80B/C/D lines
are filled dash outlines. Only the 80A is extracted (VISION3 250D's tungsten rating is for
the 80A). The axes are pinned by the plot's gridlines: the frame's left and right edges
are 400 and 700 nm, the bottom and top gridlines density 0 and 3.

Usage:
    python scripts/digitize_wratten80.py [--pdf PATH] [--out data/filters/wratten_80_series.csv]
"""

from __future__ import annotations

import argparse
import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PDF_NAME = "Color-Conversion-Filters-W2-80-series.pdf"
URL = "https://www.kodak.com/content/products-brochures/Film/" + PDF_NAME


def extract(pdf: Path) -> tuple[np.ndarray, dict]:
    """(n, 2) array of (wavelength nm, diffuse density) along the 80A path, and the axes."""
    import pymupdf

    page = pymupdf.open(pdf)[0]
    rot = page.rotation_matrix  # drawings come in unrotated page space
    drawings = page.get_drawings()

    def segments(d):
        return [(it[1] * rot, it[2] * rot) for it in d["items"] if it[0] == "l"]

    # the plot frame is the thin rectangle around the largest white fill
    frame = max((d for d in drawings if d["type"] == "f" and d.get("fill") == (1.0, 1.0, 1.0)),
                key=lambda d: d["rect"].width * d["rect"].height)["rect"] * rot
    x0, x1 = frame.x0, frame.x1
    # horizontal gridlines spanning the frame (thin strokes)
    grid_y = sorted({round(a.y, 2) for d in drawings if d["type"] == "s" and (d.get("width") or 0) < 0.3
                     for a, b in segments(d) if abs(a.y - b.y) < 1e-3 and abs(abs(a.x - b.x) - frame.width) < 1})
    y_d0, y_d3 = max(grid_y), min(grid_y)
    # the solid 80A line: the only stroked path with many segments
    path = max((d for d in drawings if d["type"] == "s"), key=lambda d: len(d["items"]))
    pts = [segments(path)[0][0]] + [b for _, b in segments(path)]
    p = np.array([(q.x, q.y) for q in pts])
    nm = 400.0 + (p[:, 0] - x0) / (x1 - x0) * 300.0
    dens = (y_d0 - p[:, 1]) / (y_d0 - y_d3) * 3.0
    # the labels pin the same axes: check them
    labels = {w[4]: pymupdf.Rect(w[:4]) * rot for w in page.get_text("words")
              if w[4] in ("400", "700", "0.0", "3.0")}
    axis = dict(x_frame_pt=(x0, x1), y_d0=y_d0, y_d3=y_d3, n_gridlines=len(grid_y),
                label_x=((labels["400"].x0 + labels["400"].x1) / 2, (labels["700"].x0 + labels["700"].x1) / 2),
                label_y=((labels["0.0"].y0 + labels["0.0"].y1) / 2, (labels["3.0"].y0 + labels["3.0"].y1) / 2),
                n_points=len(p))
    return np.column_stack([nm, dens]), axis


def resample(curve: np.ndarray, step: float = 2.0) -> np.ndarray:
    """Average points sharing a wavelength (vertical device steps), then sample every
    ``step`` nm inside the path's range."""
    wl, inv = np.unique(np.round(curve[:, 0], 6), return_inverse=True)
    d = np.bincount(inv, curve[:, 1]) / np.bincount(inv)
    grid = np.arange(np.ceil(wl[0] / step) * step, wl[-1] + 1e-9, step)
    return np.column_stack([grid, np.interp(grid, wl, d)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", type=Path, default=REPO / "datasheets" / PDF_NAME)
    ap.add_argument("--out", type=Path, default=REPO / "data/filters/wratten_80_series.csv")
    args = ap.parse_args()
    curve, axis = extract(args.pdf)
    s = resample(curve)
    with open(args.out, "w") as f:
        for line in [
            'source: Kodak, "KODAK WRATTEN 2 Optical Filter / Conversion 80 Series (Blue)", spectral',
            f"  transmittance sheet (PDF created 2008-11-04), {URL}",
            "Kodak's notice: the data are typical of production coatings, not standards",
            f"80A read from the chart's vector path ({axis['n_points']} points at the PostScript driver's 0.24 pt",
            "  device resolution: 0.13 nm, 0.006 density); 80B/C/D are drawn as dash outlines and not extracted",
            f"x axis: frame edges at {axis['x_frame_pt'][0]:.2f} / {axis['x_frame_pt'][1]:.2f} pt = 400 / 700 nm "
            f"(label centres {np.round(axis['label_x'], 2).tolist()} pt)",
            f"density axis: bottom / top gridlines at {axis['y_d0']} / {axis['y_d3']} pt = density 0 / 3 (linear; "
            f"label centres {np.round(axis['label_y'], 2).tolist()} pt)",
            f"the path runs {s[0, 0]:.0f}-{s[-1, 0]:.0f} nm (Excel's smoothed line stops ~2 nm inside the axis ends);",
            "  sampled every 2 nm; diffuse_density = -log10(transmittance); no data outside that range",
            f"read by scripts/digitize_wratten80.py on {datetime.date.today().isoformat()}",
        ]:
            f.write(f"# {line}\n")
        f.write("filter,wavelength_nm,diffuse_density,transmittance\n")
        for wl, d in s:
            f.write(f"80A,{wl:.0f},{d:.4f},{10 ** -d:.5f}\n")
    print(f"80A {len(s)} pts {s[0, 0]:.0f}-{s[-1, 0]:.0f} nm  D {s[:, 1].min():.3f}-{s[:, 1].max():.3f}")
    print(axis)


if __name__ == "__main__":
    main()
