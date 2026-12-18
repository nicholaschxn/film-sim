"""Shared tools for digitizing Kodak datasheet graphs (raster images in the PDFs).

Used by scripts/digitize_5222.py, scripts/digitize_5219.py and scripts/digitize_2383.py:

1. Extract each graph image at native resolution from the PDF.
2. Calibrate each axis by least-squares fit to the pixel positions of labelled tick
   marks / gridlines (log10 for log axes). Fit residuals are written to the CSVs.
3. Trace each curve with a gated tracker: step one pixel column at a time, predict the
   next position from the recent slope, and take the centre of the nearest dark run
   inside the gate. Steep segments switch to row-by-row tracking. Gridline pixels are
   masked and bridged so crossings don't bias the centre.
4. Resample to a regular grid and write CSV with a commented provenance header.

Overlay helpers plot a CSV back over its graph for the checkpoint (outputs contain Kodak
graphics, so they go to the gitignored out/ directory).
"""

from __future__ import annotations

import csv
import datetime as _dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf

REPO = Path(__file__).resolve().parents[1]
DARK = 160  # grey level below which a pixel counts as ink (0 = black, 255 = white)


# --------------------------------------------------------------------------- images


def extract_graphs(pdf: Path, graphs: dict) -> dict[str, np.ndarray]:
    """Return each graph as a greyscale uint8 array (row 0 = top).

    graphs: name -> (page index, image xref, expected (width, height)).
    """
    doc = pymupdf.open(pdf)
    out = {}
    for name, (page, xref, (w, h)) in graphs.items():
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


def trace_family(img, x_seed, seeds_y, x_left, x_right, region, gate=6, fit_n=6, max_miss=0):
    """Trace several curves that never cross, all at once, column by column.

    seeds_y must be ordered top to bottom in the image, at a column x_seed where every
    curve is a separate run. Where curves overlap into one dark run (e.g. the toe of
    the characteristic curves), the run is split using the single-line width: the
    first curve's centre is half a line width below the run's top edge, the last
    curve's is half a line width above its bottom edge, and any in between keep their
    predicted positions clipped into that range. Order is always preserved.
    max_miss: columns a curve may go without ink near its prediction (gaps in dotted
    lines, or where dots merge into a crossing curve) before it is considered ended.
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
        miss = [0] * n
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
                j = int(np.argmin([abs(c - preds[i]) for c in centres])) if runs else -1
                if j < 0 or preds[i] < runs[j][0] - gate or preds[i] > runs[j][1] + gate:
                    miss[i] += 1
                    if miss[i] > max_miss:
                        alive[i] = False  # curve has ended
                    else:
                        last[i].append((float(x), float(preds[i])))  # coast on the prediction
                    continue
                miss[i] = 0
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


# --------------------------------------------------------------------------- output


def header(source: str, script: str, lines: list[str]) -> str:
    today = _dt.date.today().isoformat()
    base = [f"source: {source}", *lines,
            f"digitized by {script} on {today} (traced from the embedded raster graph)"]
    return "\n".join("# " + s for s in base) + "\n"


def resample(x, y, grid, end_frac=0.0):
    o = np.argsort(x)
    x, y = x[o], y[o]
    # collapse duplicate x (average)
    ux, inv = np.unique(x, return_inverse=True)
    uy = np.bincount(inv, y) / np.bincount(inv)
    # end_frac > 0 drops grid points within that fraction of a step of a traced end, which
    # would otherwise print as near-duplicates of it (0 keeps the Double-X 5222 data as is)
    tol = max(end_frac * float(np.median(np.diff(grid))), 1e-9) if len(grid) > 1 else 1e-9
    grid = grid[(grid > ux[0] + tol) & (grid < ux[-1] - tol)]
    grid = np.r_[ux[0], grid, ux[-1]]  # keep the traced end points so no range is lost
    return grid, np.interp(grid, ux, uy)


# --------------------------------------------------------------------------- overlay check


def read_csv(path: Path) -> dict[str, np.ndarray]:
    with open(path) as f:
        rows = [r for r in csv.reader(line for line in f if not line.startswith("#"))]
    hdr, body = rows[0], rows[1:]
    out = {}
    for i, h in enumerate(hdr):
        col = [r[i] for r in body]
        try:
            out[h] = np.array([float(v) for v in col])
        except ValueError:  # text column (layer, curve, quantity names)
            out[h] = np.array(col)
    return out


def panel(ax, img, xa, ya, xticks, yticks, series, crop=None, title=""):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    for v in xticks:
        ax.axvline(float(xa.to_pixel(v)), color="c", lw=0.6, ls="--", alpha=0.8)
    for v in yticks:
        ax.axhline(float(ya.to_pixel(v)), color="c", lw=0.6, ls="--", alpha=0.8)
    for x, y in series:
        ax.plot(xa.to_pixel(x), ya.to_pixel(y), ".", color="r", ms=2.5 if crop else 1.2)
    if crop:
        x0, y0, x1, y1 = crop
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def figure(out_dir: Path, name, img, xa, ya, xt, yt, series, crops):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = 1 + len(crops)
    fig, axs = plt.subplots(1, n, figsize=(6 * n, 6), dpi=150)
    axs = np.atleast_1d(axs)
    panel(axs[0], img, xa, ya, xt, yt, series, title=f"{name}: full graph")
    for ax, (label, c) in zip(axs[1:], crops):
        panel(ax, img, xa, ya, xt, yt, series, crop=c, title=f"zoom: {label}")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / f"overlay_{name}.png")
    plt.close(fig)


# --------------------------------------------------------------------------- image clean-up


def remove_grid(img: np.ndarray, rows=(), cols=(), reach: int = 3) -> np.ndarray:
    """Copy of ``img`` with gridline pixels repainted from their neighbours.

    A gridline pixel becomes ink only where ink continues across the line: for a
    vertical gridline, ink within ``reach`` px on both the left and the right in the same
    row (or a neighbouring row, for sloped curves); likewise above/below for horizontal
    gridlines. Curves crossing a gridline stay continuous, the gridline itself vanishes.
    """
    out = img.copy()
    ink = img < DARK
    H, W = img.shape
    rows, cols = sorted(set(rows)), sorted(set(cols))
    grid_r = np.zeros(H, bool)
    grid_r[rows] = True
    grid_c = np.zeros(W, bool)
    grid_c[cols] = True
    out[:, grid_c] = 255
    out[grid_r, :] = 255

    def near(mask, axis, sign):
        acc = np.zeros_like(mask)
        for k in range(1, reach + 1):
            sh = np.roll(mask, sign * k, axis=axis)
            acc |= sh | np.roll(sh, 1, axis=1 - axis) | np.roll(sh, -1, axis=1 - axis)
        return acc

    clean = ink & ~grid_c[None, :] & ~grid_r[:, None]
    fill_c = near(clean, 1, 1) & near(clean, 1, -1) & grid_c[None, :]
    fill_r = near(clean, 0, 1) & near(clean, 0, -1) & grid_r[:, None]
    out[fill_c | fill_r] = 0
    return out


def split_by_component_size(img: np.ndarray, min_solid: int):
    """(solid, broken) images: ink components with ≥ min_solid pixels vs. smaller ones
    (dots and short dashes). Each output is white except for its own ink."""
    from scipy import ndimage as ndi

    ink = img < DARK
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    sizes = ndi.sum(ink, lab, index=np.arange(1, n + 1))
    big = np.isin(lab, np.where(sizes >= min_solid)[0] + 1)
    solid = np.where(big, 0, 255).astype(np.uint8)
    broken = np.where(ink & ~big, 0, 255).astype(np.uint8)
    return solid, broken


def close_horizontal(img: np.ndarray, gap: int) -> np.ndarray:
    """Join dots/dashes along x: fill white gaps of up to ``gap`` px between ink in a row,
    and blur one row up/down so that slightly sloped dotted lines connect."""
    from scipy import ndimage as ndi

    ink = img < DARK
    closed = ndi.binary_closing(ink, structure=np.ones((1, gap + 1), bool))
    closed |= ndi.binary_closing(ink, structure=np.eye(gap + 1, dtype=bool)[::-1]) | ndi.binary_closing(
        ink, structure=np.eye(gap + 1, dtype=bool))
    return np.where(closed, 0, 255).astype(np.uint8)


def trace_rows(img, seed, direction, stop, grid_rows=(), grid_cols=(), gate=5, max_miss=6, region=None):
    """Trace a steep curve stepping one pixel row at a time (``trace`` on the transposed
    image). seed = (x, y); direction = +1 (down) or -1 (up); stops at row ``stop``.
    Returns (x, y) points."""
    reg = None if region is None else (region[1], region[0], region[3], region[2])
    pts = trace(img.T, (seed[1], seed[0]), direction, stop, grid_rows=grid_cols, grid_cols=grid_rows, gate=gate,
                max_miss=max_miss, steep=None, region=reg)
    return pts[:, ::-1]


def join(*segments):
    """Concatenate traced segments into one curve sorted by x (duplicates averaged later
    by ``resample``)."""
    pts = np.vstack(segments)
    return pts[np.argsort(pts[:, 0], kind="stable")]


def trace_crossing(img, seed, direction, stop, gate=4, fit_n=8, max_coast=25, region=None):
    """Trace one curve column by column through crossings with other curves.

    The next position is predicted by a straight-line fit to the last ``fit_n`` accepted
    points. A column's ink run is accepted only if it is a single line: centre within
    ``gate`` (+ half the slope) of the prediction and no longer than a single line of
    that slope. Merged runs (crossings, tangent curves) and empty columns (gaps in
    dashed lines) are coasted over on the prediction, unrecorded, for at most
    ``max_coast`` columns. Returns (x, y) points of accepted columns only.
    """
    H = img.shape[0]
    ink = img < DARK
    if region is not None:
        x0, y0, x1, y1 = region
        allowed = np.zeros_like(ink)
        allowed[y0:y1, x0:x1] = True
        ink &= allowed
    nomask = np.zeros(H, bool)
    sx, sy = seed
    runs = _runs_1d(ink[:, sx], nomask, max(sy - gate, 0), min(sy + gate + 1, H))
    if not runs:
        raise ValueError(f"seed {seed} is not within {gate} px of any ink")
    s, e = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - sy))
    width = e - s + 1
    pts = [(float(sx), (s + e) / 2)]
    x, coast = sx, 0
    while True:
        x += direction
        if (x - stop) * direction > 0:
            break
        p = np.array(pts[-fit_n:])
        if len(p) >= 3:
            k, c = np.polyfit(p[:, 0], p[:, 1], 1)
        else:
            k, c = 0.0, p[-1, 1]
        pred = c + k * x
        lo, hi = int(max(pred - gate - abs(k) - width, 0)), int(min(pred + gate + abs(k) + width + 1, H))
        runs = _runs_1d(ink[:, x], nomask, lo, hi)
        # whole runs (extend past the window)
        full = []
        for s, e in runs:
            while s > 0 and ink[s - 1, x]:
                s -= 1
            while e < H - 1 and ink[e + 1, x]:
                e += 1
            full.append((s, e))
        # a single line of width w and slope k covers about w*sqrt(1+k^2) + |k| rows per column
        max_len = width * np.hypot(1.0, k) + abs(k) + 2
        g = gate + 0.5 * abs(k)
        ok = [(s, e) for s, e in full if abs((s + e) / 2 - pred) <= g and (e - s + 1) <= max_len]
        if ok:
            s, e = min(ok, key=lambda r: abs((r[0] + r[1]) / 2 - pred))
            pts.append((float(x), (s + e) / 2))
            coast = 0
        else:
            coast += 1
            if coast > max_coast:
                break
    return np.array(pts)


def trace_crossing_rows(img, seed, direction, stop, gate=4, fit_n=8, max_coast=25, region=None):
    """``trace_crossing`` stepping one pixel row at a time (for near-vertical curves).
    seed = (x, y); direction = +1 (down) / -1 (up); returns (x, y) points."""
    reg = None if region is None else (region[1], region[0], region[3], region[2])
    pts = trace_crossing(img.T, (seed[1], seed[0]), direction, stop, gate=gate, fit_n=fit_n,
                         max_coast=max_coast, region=reg)
    return pts[:, ::-1]
