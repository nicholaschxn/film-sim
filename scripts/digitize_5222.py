"""Digitize the graphs in the EASTMAN DOUBLE-X 5222/7222 datasheet into CSV.

Source: KODAK Publication H-1-5222, "EASTMAN DOUBLE-X Negative Film 5222 / 7222,
Technical Data", March 2022 (revised 3-22).

The datasheet's graphs are embedded raster images (~740 px wide), not vector paths,
so curves are traced from pixels:

1. Extract each graph image at native resolution from the PDF.
2. Calibrate each axis by least-squares fit to the pixel positions of labelled tick
   marks / gridlines (log10 for log axes). Fit residuals are written to the CSVs.
3. Trace each curve with a gated tracker: step one pixel column at a time, predict the
   next position from the recent slope, and take the centre of the nearest dark run
   inside the gate. Steep segments switch to row-by-row tracking. Gridline pixels are
   masked and bridged so crossings don't bias the centre.
4. Resample to a regular grid and write CSV with a commented provenance header.

Usage:
    python scripts/digitize_5222.py [--pdf datasheets/DOUBLEX-Technical-Data-EN.pdf]
                                    [--out data/double_x_5222] [--debug out/step1]

The PDF itself is not redistributed (see README for the Kodak link).
"""

from __future__ import annotations

import argparse
import datetime as _dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf

REPO = Path(__file__).resolve().parents[1]
SOURCE = 'KODAK Publication H-1-5222, "EASTMAN DOUBLE-X Negative Film 5222 / 7222", March 2022 (revised 3-22)'
DARK = 160  # grey level below which a pixel counts as ink (0 = black, 255 = white)


# --------------------------------------------------------------------------- images

# (page index, image xref, expected width x height) for each graph in the March 2022 PDF.
GRAPHS = {
    "mtf": (1, 5, (741, 615)),
    "sensitometry": (2, 10, (734, 751)),
    "spectral": (2, 11, (740, 688)),
}


def extract_graphs(pdf: Path) -> dict[str, np.ndarray]:
    """Return each graph as a greyscale uint8 array (row 0 = top)."""
    doc = pymupdf.open(pdf)
    out = {}
    for name, (page, xref, (w, h)) in GRAPHS.items():
        xrefs = [im[0] for im in doc[page].get_images()]
        if xref not in xrefs:
            raise RuntimeError(f"{name}: image xref {xref} not on page {page + 1}; different PDF revision?")
        pix = pymupdf.Pixmap(doc, xref)
        if (pix.width, pix.height) != (w, h):
            raise RuntimeError(f"{name}: expected {w}x{h} image, got {pix.width}x{pix.height}")
        if pix.n - pix.alpha != 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3]
        out[name] = (rgb.astype(float) @ [0.299, 0.587, 0.114]).astype(np.uint8)
    return out


# --------------------------------------------------------------------------- axes


@dataclass
class Axis:
    """Maps pixel coordinate <-> data value, fitted to labelled tick positions."""

    pixels: list[float]
    values: list[float]
    log: bool = False
    piecewise: bool = False  # interpolate between ticks instead of a global linear fit

    def __post_init__(self):
        p = np.asarray(self.pixels, float)
        v = np.log10(self.values) if self.log else np.asarray(self.values, float)
        order = np.argsort(p)
        self._p, self._v = p[order], v[order]
        if not self.piecewise:
            self.slope, self.intercept = np.polyfit(p, v, 1)
            pred = (v - self.intercept) / self.slope
            self.residual_px = float(np.max(np.abs(pred - p)))
        else:
            self.residual_px = 0.0

    def _lin(self, px):
        px = np.asarray(px, float)
        if self.piecewise:
            return _interp_extrap(px, self._p, self._v)  # end segments extended linearly
        return self.intercept + self.slope * px

    def _inv(self, lin):
        lin = np.asarray(lin, float)
        if self.piecewise:
            o = np.argsort(self._v)
            return _interp_extrap(lin, self._v[o], self._p[o])
        return (lin - self.intercept) / self.slope

    def to_value(self, px):
        lin = self._lin(px)
        return 10**lin if self.log else lin

    def to_pixel(self, value):
        value = np.asarray(value, float)
        return self._inv(np.log10(value) if self.log else value)

    def describe(self) -> str:
        kind = "log10" if self.log else "linear"
        if self.piecewise:
            return f"{kind}, piecewise between ticks at px {self.pixels} = {self.values}"
        return f"{kind} least-squares fit to ticks at px {self.pixels} = {self.values}; max residual {self.residual_px:.2f} px"


def _interp_extrap(x, xp, fp):
    x = np.asarray(x, float)
    xs = np.atleast_1d(x)
    y = np.interp(xs, xp, fp)
    lo, hi = xs < xp[0], xs > xp[-1]
    y[lo] = fp[0] + (xs[lo] - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0])
    y[hi] = fp[-1] + (xs[hi] - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
    return y.reshape(x.shape)


# --------------------------------------------------------------------------- tracing


def _runs_1d(ink: np.ndarray, masked: np.ndarray, lo: int, hi: int):
    """Dark runs in ink[lo:hi]; masked pixels (gridlines) are bridged if ink neighbours them."""
    seg = ink[lo:hi].copy()
    m = masked[lo:hi]
    if m.any():
        # a masked pixel counts as ink if the nearest unmasked pixels on both sides
        # (within 3 px) are ink, or if it touches ink on one side and the other side
        # is also masked (thick gridline).
        n = len(seg)
        for i in np.where(m)[0]:
            left = next((seg[j] for j in range(i - 1, max(i - 4, -1), -1) if not m[j]), False)
            right = next((seg[j] for j in range(i + 1, min(i + 4, n)) if not m[j]), False)
            seg[i] = left and right
    idx = np.where(seg)[0]
    if idx.size == 0:
        return []
    br = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[br + 1]] + lo
    ends = np.r_[idx[br], idx[-1]] + lo
    return list(zip(starts.tolist(), ends.tolist()))


def trace(
    img: np.ndarray,
    seed: tuple[int, int],
    direction: int,
    stop: int,
    grid_rows=(),
    grid_cols=(),
    gate: int = 7,
    max_miss: int = 6,
    steep: float | None = 1.5,
    region: tuple[int, int, int, int] | None = None,
):
    """Trace a dark curve from seed=(x, y) stepping in x by `direction` until x == stop.

    If |dy/dx| exceeds `steep`, switch to stepping in y (row mode) and continue until the
    curve ends. Returns an (N, 2) float array of (x, y) pixel centres along the curve.
    region = (x0, y0, x1, y1) limits where ink is accepted.
    """
    H, W = img.shape
    ink = img < DARK
    mask = np.zeros_like(ink)
    mask[list(grid_rows), :] = True
    mask[:, list(grid_cols)] = True
    if region is not None:
        x0, y0, x1, y1 = region
        allowed = np.zeros_like(ink)
        allowed[y0:y1, x0:x1] = True
        ink &= allowed

    # snap the hand-picked seed onto the centre of the nearest ink run in its column
    sx, sy = seed
    runs = _runs_1d(ink[:, sx], mask[:, sx], max(sy - gate, 0), min(sy + gate + 1, H))
    if not runs:
        raise ValueError(f"seed {seed} is not within {gate} px of any ink")
    s, e = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - sy))
    pts = [(float(sx), (s + e) / 2)]
    x = sx
    miss = 0
    mode = "col"
    while True:
        if len(pts) >= 3:
            (xa, ya), (xb, yb) = pts[-3], pts[-1]
            slope = (yb - ya) / (xb - xa) if xb != xa else np.inf
        else:
            slope = 0.0
        if mode == "col" and steep is not None and abs(slope) > steep:
            mode = "row"
            ydir = int(np.sign(slope * direction)) or 1
            y = int(round(pts[-1][1]))
            miss = 0
        if mode == "col":
            x += direction
            if (x - stop) * direction > 0:
                break
            if x in grid_cols:
                continue
            px, py = pts[-1]
            pred = py + slope * (x - px) if np.isfinite(slope) else py
            lo, hi = int(max(pred - gate, 0)), int(min(pred + gate + 1, H))
            runs = _runs_1d(ink[:, x], mask[:, x], lo, hi)
            # widen to whole runs that poke out of the gate
            if not runs:
                miss += 1
                if miss > max_miss:
                    break
                continue
            miss = 0
            best = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - pred))
            s, e = best
            while s > 0 and ink[s - 1, x]:
                s -= 1
            while e < H - 1 and ink[e + 1, x]:
                e += 1
            pts.append((float(x), (s + e) / 2))
        else:  # row mode
            y += ydir
            if y < 0 or y >= H:
                break
            if y in grid_rows:
                continue
            (xa, ya), (xb, yb) = pts[-3], pts[-1]
            dxdy = (xb - xa) / (yb - ya) if yb != ya else 0.0
            pred = xb + dxdy * (y - yb)
            lo, hi = int(max(pred - gate, 0)), int(min(pred + gate + 1, W))
            runs = _runs_1d(ink[y, :], mask[y, :], lo, hi)
            if not runs:
                miss += 1
                if miss > max_miss:
                    break
                continue
            miss = 0
            best = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - pred))
            s, e = best
            while s > 0 and ink[y, s - 1]:
                s -= 1
            while e < W - 1 and ink[y, e + 1]:
                e += 1
            pts.append(((s + e) / 2, float(y)))
    return np.array(pts)


def trace_both_ways(img, seed, x_left, x_right, **kw):
    left = trace(img, seed, -1, x_left, **kw)[::-1]
    right = trace(img, seed, +1, x_right, **kw)
    return np.vstack([left[:-1], right])


def trace_family(img, x_seed, seeds_y, x_left, x_right, region, gate=6, fit_n=6):
    """Trace several curves that never cross, all at once, column by column.

    seeds_y must be ordered top to bottom in the image, at a column x_seed where every
    curve is a separate run. Where curves overlap into one dark run (e.g. the toe of
    the characteristic curves), the run is split using the single-line width: the
    first curve's centre is half a line width below the run's top edge, the last
    curve's is half a line width above its bottom edge, and any in between keep their
    predicted positions clipped into that range. Order is always preserved.
    Returns a list of (N, 2) arrays of (x, y), one per curve, sorted by x.
    """
    H = img.shape[0]
    x0, y0, x1, y1 = region
    ink = np.zeros_like(img, dtype=bool)
    ink[y0:y1, x0:x1] = img[y0:y1, x0:x1] < DARK
    nomask = np.zeros(H, dtype=bool)
    n = len(seeds_y)

    def runs_at(x, lo, hi):
        return _runs_1d(ink[:, x], nomask, max(lo, 0), min(hi, H))

    seed_runs = runs_at(x_seed, int(min(seeds_y)) - gate, int(max(seeds_y)) + gate + 1)
    start, widths = [], []
    for sy in seeds_y:
        s, e = min(seed_runs, key=lambda r: abs((r[0] + r[1]) / 2 - sy))
        start.append((s + e) / 2)
        widths.append(e - s + 1)
    if len(set(start)) != n:
        raise ValueError(f"seeds at x={x_seed} are not on {n} separate runs")

    tracks = [[(float(x_seed), y)] for y in start]
    for direction, stop in ((-1, x_left), (+1, x_right)):
        side = [[] for _ in range(n)]
        last = [[(float(x_seed), y)] for y in start]
        alive = [True] * n
        w = float(np.median(widths))
        x = x_seed
        while any(alive):
            x += direction
            if (x - stop) * direction > 0:
                break
            preds = []
            for tr in last:
                p = np.array(tr[-fit_n:])
                if len(p) >= 3:
                    k, c = np.polyfit(p[:, 0], p[:, 1], 1)
                    preds.append(c + k * x)
                else:
                    preds.append(p[-1, 1])
            live = [i for i in range(n) if alive[i]]
            runs = runs_at(x, int(min(preds[i] for i in live)) - gate, int(max(preds[i] for i in live)) + gate + 2)
            centres = [(s + e) / 2 for s, e in runs]
            assign = {}
            for i in live:
                if not runs:
                    alive[i] = False
                    continue
                j = int(np.argmin([abs(c - preds[i]) for c in centres]))
                s, e = runs[j]
                if preds[i] < s - gate or preds[i] > e + gate:
                    alive[i] = False  # curve has ended
                    continue
                assign[i] = j
            # preserve top-to-bottom order of run indices
            prev = -1
            for i in sorted(assign):
                assign[i] = max(assign[i], prev)
                prev = assign[i]
            members: dict[int, list[int]] = {}
            for i, j in assign.items():
                members.setdefault(j, []).append(i)
            singles = [runs[j][1] - runs[j][0] + 1 for j, m in members.items() if len(m) == 1]
            if singles:
                w = 0.8 * w + 0.2 * float(np.median(singles))
            for j, m in members.items():
                s, e = runs[j]
                m = sorted(m)
                if len(m) == 1:
                    ys = [(s + e) / 2]
                else:
                    top, bot = s + (w - 1) / 2, e - (w - 1) / 2
                    if bot <= top:
                        ys = [(s + e) / 2] * len(m)
                    else:
                        ys = np.clip([preds[i] for i in m], top, bot)
                        ys[0], ys[-1] = top, bot
                        ys = np.maximum.accumulate(ys)
                for i, y in zip(m, ys):
                    side[i].append((float(x), float(y)))
                    last[i].append((float(x), float(y)))
        for i in range(n):
            tracks[i] = side[i][::-1] + tracks[i] if direction < 0 else tracks[i] + side[i]
    return [np.array(t) for t in tracks]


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


# --------------------------------------------------------------------------- output


def header(lines: list[str]) -> str:
    today = _dt.date.today().isoformat()
    base = [
        f"source: {SOURCE}",
        *lines,
        f"digitized by scripts/digitize_5222.py on {today} (traced from the embedded raster graph)",
    ]
    return "\n".join("# " + s for s in base) + "\n"


def resample(x, y, grid):
    o = np.argsort(x)
    x, y = x[o], y[o]
    # collapse duplicate x (average)
    ux, inv = np.unique(x, return_inverse=True)
    uy = np.bincount(inv, y) / np.bincount(inv)
    grid = grid[(grid > ux[0] + 1e-9) & (grid < ux[-1] - 1e-9)]
    grid = np.r_[ux[0], grid, ux[-1]]  # keep the traced end points so no range is lost
    return grid, np.interp(grid, ux, uy)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", type=Path, default=REPO / "datasheets/DOUBLEX-Technical-Data-EN.pdf")
    ap.add_argument("--out", type=Path, default=REPO / "data/double_x_5222")
    ap.add_argument("--debug", type=Path, default=REPO / "out/step1",
                    help="where to write raw traces and graph images for the overlay check (gitignored)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.debug.mkdir(parents=True, exist_ok=True)

    imgs = extract_graphs(args.pdf)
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
