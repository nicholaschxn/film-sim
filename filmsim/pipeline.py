"""RAW → film exposure → development → scan.

Exposure anchor (the Step 6 convention)
---------------------------------------
The photo is treated as a scene metered by an averaging reflected-light meter set to
the stock's exposure index:

* Meter reading = the arithmetic mean of photopic luminance Y over the whole frame.
  An averaging meter integrates light over its field, so the mean is linear, not
  geometric.
* ISO 2720 / ISO 12232 camera exposure. A surface whose luminance equals the meter
  reading receives focal-plane exposure

      H_m = q · K / EI,   q = 0.65 (lens transmittance, vignetting, cos⁴),  K = 12.5,

  which is 0.0325 lux-s at EI 250 (daylight EI from H-1-5222, p.1).
* Every pixel's film exposure is then H = H_m · 2^ev · F / meter reading, where F is
  the film-weighted luminance (``filmsim.spectral``) and ``ev`` is a user exposure
  offset.

The RAW's absolute scale and the camera's own exposure choice are not used. For iPhone
ProRAW files, the camera's intent (data × 2^BaselineExposure with mid-grey at 0.18)
came out 1–2.4 EV darker than this convention on the sample photos.

Like a real averaging meter, this underexposes the subject in scenes dominated by
bright sky or light sources, and overexposes dark scenes. ``ev`` corrects it, just as
a photographer would.

Film format: the image's long edge is ``film_long_edge_mm`` (36 mm, a 35 mm still
frame), so pixel pitch = 36 mm / long-edge pixels.

Spread (Step 7)
---------------
Before development, the exposure map goes through ``filmsim.spread``: emulsion
scattering and development adjacency, fitted to Kodak's MTF. It is applied at the
pixel grid, so it only changes detail the photo actually has.

Scan (a simple scanner curve, not a model of a scanner or print)
---------------------------------------------------------------
1. Undo the negative's contrast: L = 0.18 · 10^((D − D_m) / γ). D_m is the analytic
   density at H_m and γ is Kodak's printed gamma for the development time. Metered
   mid-grey therefore maps back to 18%.
2. Black point at the clear film: subtract L at the base + fog density.
3. Shoulder: an extended-Reinhard curve that sends the film's maximum density (every
   grain developed) exactly to white, with a pre-scale that keeps mid-grey at 18%.
4. sRGB transfer function, quantized to 16 bits.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import datasheet, fit, model, render_ref, spectral, spread
from .rawfile import LinearImage

Q_FOCAL_PLANE = 0.65  # ISO 2720 / ISO 12232 lens/vignetting factor
K_METER = 12.5  # reflected-light meter calibration constant (ISO 2720), cd·s/m²
TONE_FIT_JSON = datasheet.DATA_DIR / "double_x_5222" / "tone_fit.json"
MTF_FIT_JSON = datasheet.DATA_DIR / "double_x_5222" / "mtf_fit.json"
DEFAULT_TIME_MIN = 6.5
FILM_LONG_EDGE_MM = 36.0
MAX_LATTICE = 32  # the kernel keeps up to 32 x 32 points in registers; coarser pitch beyond
PIPELINE_THREADS = 4  # strips processed at once (the M1 has 4 performance cores)
SHOULDER_LOG_E = -0.4  # highest datasheet exposure (log10 lux-s); above it the tone model extrapolates


def datasheet_value(name: str) -> float:
    d = datasheet.load_csv(datasheet.DATA_DIR / "double_x_5222" / "datasheet_values.csv")
    return float(d["value"][list(d["name"]).index(name)])


def metered_exposure(ei: float) -> float:
    """Focal-plane exposure (lux-s) of a surface at the meter reading, ISO 2720."""
    return Q_FOCAL_PLANE * K_METER / ei


def printed_gamma(time_min: float) -> float:
    d = datasheet.load_csv(datasheet.DATA_DIR / "double_x_5222" / "characteristic_curves.csv")
    t = np.asarray(d["dev_time_min"], float)
    g = np.asarray(d["gamma_label"], float)[np.isclose(t, time_min)]
    if g.size == 0:
        raise KeyError(f"no datasheet curve at {time_min} min")
    return float(g[0])


# --------------------------------------------------------------------------- exposure


@dataclass
class ExposurePlan:
    ei: float
    ev: float
    meter_reading: float  # mean photopic Y of the frame (relative units)
    metered_lux_s: float  # H_m
    film_rgb_weights: tuple[float, float, float]  # camera RGB → film-weighted luminance
    lux_s_per_unit: float  # H = lux_s_per_unit * F

    def exposure(self, rgb: np.ndarray) -> np.ndarray:
        return (rgb @ np.asarray(self.film_rgb_weights, np.float32)) * np.float32(self.lux_s_per_unit)


def plan_exposure(img: LinearImage, ei: float | None = None, ev: float = 0.0,
                  meter_step: int = 4) -> ExposurePlan:
    ei = datasheet_value("exposure_index_daylight") if ei is None else float(ei)
    y_rgb = img.camera_to_xyz[1]
    f_rgb = spectral.xyz_weights() @ img.camera_to_xyz
    meter = float(np.mean(img.rgb(step=meter_step) @ y_rgb.astype(np.float32), dtype=np.float64))
    if not meter > 0:
        raise ValueError("frame is black: cannot meter")
    hm = metered_exposure(ei)
    return ExposurePlan(ei, float(ev), meter, hm, tuple(float(v) for v in f_rgb), hm * 2.0**ev / meter)


def bin_pixels(a: np.ndarray, n: int) -> np.ndarray:
    """Average n x n blocks (trailing rows/cols that do not fill a block are dropped)."""
    if n == 1:
        return a
    h, w = a.shape[0] // n * n, a.shape[1] // n * n
    a = a[:h, :w]
    return a.reshape(h // n, n, w // n, n, *a.shape[2:]).mean(axis=(1, 3))


# --------------------------------------------------------------------------- scan


def _srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


@dataclass
class ScanCurve:
    d_metered: float  # analytic density at H_m
    gamma: float
    d_base: float  # base + fog for this development
    d_max: float  # every-grain-developed density
    prescale: float = field(init=False)

    def __post_init__(self):
        self._lb = self._lin(self.d_base)
        self._w = self._lin(self.d_max) - self._lb
        x_grey = 0.18 - self._lb
        lo, hi = 1.0, 10.0  # solve shoulder(prescale * x_grey) = 0.18 by bisection
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self._shoulder(mid * x_grey, mid) < 0.18 else (lo, mid)
        self.prescale = 0.5 * (lo + hi)

    def _lin(self, d):
        return 0.18 * np.power(10.0, (np.asarray(d, float) - self.d_metered) / self.gamma)

    def _shoulder(self, x, s):
        w = s * self._w
        return x * (1.0 + x / (w * w)) / (1.0 + x)

    def linear(self, density: np.ndarray) -> np.ndarray:
        """Positive linear light (0..1, mid-grey 0.18) from negative density."""
        x = np.maximum(self._lin(density) - self._lb, 0.0) * self.prescale
        return np.minimum(self._shoulder(x, self.prescale), 1.0)

    def encode16(self, density: np.ndarray) -> np.ndarray:
        return np.round(_srgb(self.linear(density)) * 65535.0).astype(np.uint16)


def scan_curve(stock: model.Stock, time_min: float, metered_lux_s: float) -> ScanCurve:
    dev = stock.development(time_min)
    d_m = float(model.density(np.array([math.log10(metered_lux_s)]), stock, time_min)[0])
    return ScanCurve(d_m, printed_gamma(time_min), dev.base_fog_density, model.max_density(stock, time_min))


# --------------------------------------------------------------------------- develop


@dataclass
class DevelopReport:
    source: str
    output: str
    shape: tuple[int, int]
    crop: tuple[int, int, int, int] | None
    pixel_um: float
    lattice: int
    renderer: str  # "mlx" (every crystal), "preview" (statistical grain) or "custom"
    time_min: float
    seed: int
    exposure: dict
    scan: dict
    spread: dict | None
    frac_above_datasheet: float  # fraction of pixels exposed above log E -0.4
    frac_clipped_raw: float  # fraction of pixels with a channel at the RAW white level
    seconds: float

    def as_json(self) -> str:
        return json.dumps(asdict(self), indent=1)


def develop(img: LinearImage, out_path, *, time_min: float = DEFAULT_TIME_MIN, ei: float | None = None,
            ev: float = 0.0, seed: int = 0, binning: int = 1, crop: tuple[int, int, int, int] | None = None,
            film_long_edge_mm: float = FILM_LONG_EDGE_MM, jpeg_path=None, stock: model.Stock | None = None,
            strip_rows: int = 512, renderer=None, spread_model: spread.Spread | None = None,
            use_spread: bool = True, preview: bool = False, log=print) -> DevelopReport:
    """Develop ``img`` and write a 16-bit greyscale TIFF (and optionally a JPEG).

    crop: (x, y, width, height) in output pixels (after binning). Grains keep their
    full-frame positions, so a crop is identical to the same region of a full render.
    renderer: a ``render(H, stock, time_min, pixel_um, shape=, exposure_offset=, origin_px=,
    seed=, lattice=)`` callable. The default is the MLX renderer, which renders every
    crystal; ``preview=True`` uses ``filmsim.preview`` instead (statistical grain with the
    same mean and covariance, seconds instead of minutes).
    """
    import tifffile

    t0 = time.perf_counter()
    if preview and renderer is not None:
        raise ValueError("give either preview=True or a renderer, not both")
    renderer_name = "preview" if preview else ("mlx" if renderer is None else "custom")
    if preview:
        from .preview import PreviewRenderer

        renderer = PreviewRenderer()
    elif renderer is None:
        from .render_mlx import render as renderer
    stock = fit.from_json(TONE_FIT_JSON) if stock is None else stock
    if use_spread and spread_model is None:
        spread_model = spread.Spread.from_json(MTF_FIT_JSON)
    sp = spread_model if use_spread else None
    plan = plan_exposure(img, ei, ev)
    curve = scan_curve(stock, time_min, plan.metered_lux_s)

    full_h, full_w = img.shape[0] // binning, img.shape[1] // binning
    pixel_um = film_long_edge_mm * 1000.0 / max(full_h, full_w)
    lattice = min(MAX_LATTICE, max(1, math.ceil(pixel_um / 0.2 - 1e-9)))
    x0, y0, w, h = crop if crop else (0, 0, full_w, full_h)
    if not (0 <= x0 and 0 <= y0 and x0 + w <= full_w and y0 + h <= full_h and w > 0 and h > 0):
        raise ValueError(f"crop {crop} outside the {full_w} x {full_h} frame")
    log(f"{img.metadata.get('source', '?')}: {full_w} x {full_h} px at {pixel_um:.2f} µm/px "
        f"(film {film_long_edge_mm:g} mm long edge), lattice {lattice} x {lattice}; "
        f"rendering {w} x {h} px{' (statistical preview grain)' if preview else ''}")
    log(f"  meter: mean Y {plan.meter_reading:.4g} → {plan.metered_lux_s:.4g} lux-s at EI {plan.ei:g}"
        f"{f', {ev:+g} EV' if ev else ''}; scan: D at meter {curve.d_metered:.3f}, γ {curve.gamma}")

    margin = render_ref.exposure_margin_px(stock, time_min, pixel_um, "lattice")
    m_sp = sp.margin_px(pixel_um) if sp else 0
    out = np.empty((h, w), np.uint16)
    log_e_max = SHOULDER_LOG_E
    # Each strip is independent. CPU work (exposure, spread filters; with a thread-safe
    # renderer, also rendering and encoding) runs in a small thread pool; numpy and scipy
    # release the GIL. A GPU renderer runs on this thread, in strip order, while the pool
    # prepares the next strips. The result does not depend on the scheduling.
    parallel = bool(getattr(renderer, "thread_safe", False))
    workers = max(1, min(PIPELINE_THREADS, os.cpu_count() or 1)) if parallel else 2

    def prepare(r0):
        r1 = min(h, r0 + strip_rows)
        n_clip = int(np.count_nonzero(img.pixels[(y0 + r0) * binning:(y0 + r1) * binning,
                                                 x0 * binning:(x0 + w) * binning].max(axis=-1) >= img.white))
        # exposure for the strip plus a margin (clipped at the frame), so that crystals near
        # the strip edge are exposed as in a full-frame render: strips and crops join exactly
        # (the spread filters need a further m_sp pixels of input to be exact)
        ey0, ey1 = max(0, y0 + r0 - margin), min(full_h, y0 + r1 + margin)
        ex0, ex1 = max(0, x0 - margin), min(full_w, x0 + w + margin)
        sy0, sy1 = max(0, ey0 - m_sp), min(full_h, ey1 + m_sp)
        sx0, sx1 = max(0, ex0 - m_sp), min(full_w, ex1 + m_sp)
        raw = img.pixels[sy0 * binning:sy1 * binning, sx0 * binning:sx1 * binning]
        H = plan.exposure(bin_pixels(raw.astype(np.float32) / np.float32(img.white), binning))
        if sp:
            H = sp.apply(H, pixel_um)  # scattering and adjacency (Step 7)
        H = H[ey0 - sy0:ey1 - sy0, ex0 - sx0:ex1 - sx0]
        off = (y0 + r0 - ey0, x0 - ex0)
        n_above = int(np.count_nonzero(H[off[0]:off[0] + r1 - r0, off[1]:off[1] + w] > 10.0**log_e_max))
        job = {"r0": r0, "r1": r1, "H": H, "off": off, "n_clip": n_clip, "n_above": n_above}
        return finish(job) if parallel else job

    def finish(job):
        res = renderer(job.pop("H"), stock, time_min, pixel_um, shape=(job["r1"] - job["r0"], w),
                       exposure_offset=job["off"], origin_px=(y0 + job["r0"], x0), seed=seed, lattice=lattice)
        out[job["r0"]:job["r1"]] = curve.encode16(res.density)
        return job

    n_above = n_clip = 0
    starts = iter(range(0, h, strip_rows))
    with ThreadPoolExecutor(workers) as pool:
        pending = deque(pool.submit(prepare, r0) for r0 in itertools.islice(starts, workers))
        while pending:
            job = pending.popleft().result()
            nxt = next(starts, None)
            if nxt is not None:
                pending.append(pool.submit(prepare, nxt))
            if not parallel:
                finish(job)
            n_clip += job["n_clip"]
            n_above += job["n_above"]
            log(f"  rows {job['r1']}/{h}  ({time.perf_counter() - t0:.0f} s)")

    report = DevelopReport(
        source=str(img.metadata.get("source", "")), output=str(out_path), shape=(h, w),
        crop=tuple(crop) if crop else None, pixel_um=pixel_um, lattice=lattice, renderer=renderer_name,
        time_min=time_min, seed=seed,
        exposure={k: v for k, v in asdict(plan).items()},
        scan={"d_metered": curve.d_metered, "gamma": curve.gamma, "d_base": curve.d_base, "d_max": curve.d_max},
        spread=asdict(sp) if sp else None,
        frac_above_datasheet=n_above / (h * w), frac_clipped_raw=n_clip / (h * w * binning * binning),
        seconds=time.perf_counter() - t0)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # metadata=None: no second (tifffile "shape") ImageDescription; macOS rejects duplicates
    tifffile.imwrite(out_path, out, photometric="minisblack", description=report.as_json(), metadata=None,
                     resolution=(10000.0 / pixel_um, 10000.0 / pixel_um), resolutionunit="CENTIMETER")
    if jpeg_path:
        from PIL import Image

        Image.fromarray(np.round(out / 257.0).astype(np.uint8)).save(jpeg_path, quality=95)
    log(f"  wrote {out_path}{f' and {jpeg_path}' if jpeg_path else ''}; {report.frac_above_datasheet:.1%} of "
        f"pixels above the datasheet range (log E > {SHOULDER_LOG_E}); {report.seconds:.0f} s")
    return report
