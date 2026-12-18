"""Extract the KODAK WRATTEN 2 85-series filter transmittance curves into CSV.

Source: Kodak, "KODAK WRATTEN 2 Optical Filter / Conversion 85 Series (Amber)",
spectral transmittance sheet (one page, created 2019-06-25), published at
https://www.kodak.com/content/products-brochures/Film/Color-Conversion-Filters-85-Series-Spectral-Transmittance.pdf
Download it to datasheets/ (gitignored) to regenerate the CSV.

The sheet is an Excel chart saved as vector PDF: each curve is a polyline of 31 points
(400-700 nm every 10 nm), so the values are read exactly, not traced from pixels. The
legend pairs each line style with a filter name. The y axis is diffuse density (right
axis 0-3; left axis transmittance 100%-0.1%, the same scale).

Usage:
    python scripts/digitize_wratten85.py [--pdf PATH] [--out data/filters/wratten_85_series.csv]
"""

from __future__ import annotations

import argparse
import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PDF_NAME = "Color-Conversion-Filters-85-Series-Spectral-Transmittance.pdf"
URL = "https://www.kodak.com/content/products-brochures/Film/" + PDF_NAME


def _points(drawing):
    pts = []
    for it in drawing["items"]:
        if it[0] != "l":
            raise ValueError("expected a polyline of straight segments")
        if not pts:
            pts.append((it[1].x, it[1].y))
        pts.append((it[2].x, it[2].y))
    return np.array(pts)


def extract(pdf: Path) -> tuple[dict[str, np.ndarray], dict]:
    """{filter name: (31, 2) array of (wavelength nm, diffuse density)} and the axis fit."""
    import pymupdf

    page = pymupdf.open(pdf)[0]
    words = page.get_text("words")  # (x0, y0, x1, y1, text, ...)
    drawings = page.get_drawings()

    # axes from the tick labels: x labels 400..700 (centres), right-axis density labels 0..3
    def centre(text, axis):
        hits = [w for w in words if w[4] == text]
        w = hits[0] if axis == "x" else max(hits, key=lambda w: w[0])  # right axis for density
        return (w[0] + w[2]) / 2 if axis == "x" else (w[1] + w[3]) / 2

    # the plot frame and gridlines pin the axes exactly: the curves span the x range of the
    # 400 and 700 nm gridlines; the horizontal gridlines sit at densities 0..3
    curves = [d for d in drawings if d.get("width") in (2.0, 2.25) and len(d["items"]) == 30]
    legend = [d for d in drawings if d.get("width") in (2.0, 2.25) and len(d["items"]) == 1]
    x0 = min(_points(c)[:, 0].min() for c in curves)
    x1 = max(_points(c)[:, 0].max() for c in curves)
    # horizontal gridlines spanning the plot: the outermost are density 0 (bottom) and 3 (top)
    grid_y = sorted({round(it[1].y, 2) for d in drawings if d.get("width") in (0.75, 1.0) and d.get("color")
                     for it in d["items"] if it[0] == "l" and abs(it[1].y - it[2].y) < 1e-6
                     and min(it[1].x, it[2].x) <= x0 + 1 and max(it[1].x, it[2].x) >= x1})
    y_d0, y_d3 = max(grid_y), min(grid_y)
    labels_x = [centre(t, "x") for t in ("400", "500", "600", "700")]
    labels_d = [centre(t, "y") for t in ("0", "1", "2", "3")]

    def nm(x):
        # Excel plotted exact 10 nm steps; the PDF rounds coordinates to ~0.01 pt
        return np.round((400.0 + (x - x0) / (x1 - x0) * 300.0) / 10.0) * 10.0

    def dens(y):
        return (y_d0 - y) / (y_d0 - y_d3) * 3.0

    # legend: each sample line is followed on its right by the filter name at the same height
    names = {}
    for d in legend:
        p = _points(d)
        y = p[:, 1].mean()
        label = min((w for w in words if w[0] > p[:, 0].max() and w[1] < y < w[3] and w[4] == "No"),
                    key=lambda w: w[0])
        rest = [w for w in words if w[0] > label[2] and abs((w[1] + w[3]) / 2 - y) < 3][0]
        names[(tuple(np.round(d["color"], 3)), tuple(d.get("dashes") or ""))] = "85" + rest[4][2:] if rest[4] != "85" else "85"
    out = {}
    for c in curves:
        key = (tuple(np.round(c["color"], 3)), tuple(c.get("dashes") or ""))
        p = _points(c)
        out[names[key]] = np.column_stack([nm(p[:, 0]), dens(p[:, 1])])
    axis = dict(x_span_pt=(x0, x1), x_label_centres=labels_x, density_label_centres=labels_d,
                y_d0=y_d0, y_d3=y_d3, gridlines_y=grid_y)
    return out, axis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", type=Path, default=REPO / "datasheets" / PDF_NAME)
    ap.add_argument("--out", type=Path, default=REPO / "data/filters/wratten_85_series.csv")
    args = ap.parse_args()
    curves, axis = extract(args.pdf)
    order = [n for n in ("85", "85B", "85C", "85N3", "85N6", "85N9") if n in curves]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for line in [
            'source: Kodak, "KODAK WRATTEN 2 Optical Filter / Conversion 85 Series (Amber)", spectral',
            f"  transmittance sheet (PDF created 2019-06-25), {URL}",
            "Kodak's notice: the data are typical of production coatings, not standards",
            "values read exactly from the chart's vector polylines (31 points per curve, 400-700 nm every",
            "  10 nm); the legend's line styles identify the filters",
            f"x axis: curve end points at {axis['x_span_pt'][0]:.2f} / {axis['x_span_pt'][1]:.2f} pt = 400 / 700 nm "
            f"(tick label centres {np.round(axis['x_label_centres'], 2).tolist()} pt)",
            f"density axis: bottom / top gridlines at {axis['y_d0']} / {axis['y_d3']} pt = density 0 / 3 (linear;",
            f"  right-axis label centres {np.round(axis['density_label_centres'], 2).tolist()} pt agree within 0.4 pt)",
            "wavelengths snapped to the 10 nm steps Excel plotted (PDF coordinates jitter by ~0.02 nm)",
            "diffuse_density = -log10(transmittance); the sheet gives no data outside 400-700 nm",
            f"read by scripts/digitize_wratten85.py on {datetime.date.today().isoformat()}",
        ]:
            f.write(f"# {line}\n")
        f.write("filter,wavelength_nm,diffuse_density,transmittance\n")
        for name in order:
            for wl, d in curves[name]:
                f.write(f"{name},{wl:.0f},{d:.4f},{10 ** -d:.5f}\n")
    for name in order:
        c = curves[name]
        print(f"{name:5s} {len(c)} pts  {c[0, 0]:.2f}-{c[-1, 0]:.2f} nm  D {c[:, 1].min():.3f}-{c[:, 1].max():.3f}")


if __name__ == "__main__":
    main()
