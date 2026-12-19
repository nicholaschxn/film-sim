"""RAW → VISION3 colour negative (500T 5219 or 250D 5207) → print on VISION 2383 (or a scan) → sRGB.

The negative is the process's stock (``process.film``, a ``filmsim.stocks`` code).

1. **Exposure** (Step 10): camera RGB → reflectance spectra under the scene illuminant →
   B, G, R layer exposures in reference-equivalent lux-s. The anchor is the Step 6
   averaging meter at Kodak's EI for the stock's reference light (5219: EI 500 at 3200 K;
   5207: EI 250 in daylight), times 2^ev. No camera filter by default: a scene is shot as
   lit, as on set without a conversion filter (``filter_name`` adds one, e.g. "85", "80A").
2. **Effective exposure** (Step 13): scattering → halation → adjacency → interlayer.
   Halation's kernel is ~3 mm wide, so it is computed once over the whole frame on a
   coarse grid (``HALATION_GRID_UM``, block means, then bilinear back to pixels). The
   ~20 µm grid only blurs the halo by less than its own width; the scatter that halation
   acts on (σ ≤ 7 µm) is skipped on that grid, which conserves its energy.
3. **Development**: every crystal rendered on the GPU (``render_colour``), or the mean dye
   amounts (``grain=False``, seconds).
4. **Output**:
   * ``"print"`` (default): printed on 2383 by ``print_2383`` (printer lamp, printer lights
     from the LAD patch, xenon projection, the print's D-min as white), seen as on a
     display in a dim room (``print_2383.SCREEN``: CIECAM02 dark → dim surround, no
     flare, so blacks stay black), or bare (``THEATRE``);
   * ``"scan"``: a simple scanner: each Status M channel inverted like Step 6's B&W scan,
     the grey (timed like the print) at 18% in every channel, film channels used directly
     as sRGB channels. ``grade`` adds an automatic lab-scanner grade (``Grade``: levels
     from the frame, then an S-curve), which models the operator, not the film.

Printer lights ("timing"): by default the print is timed to the scene, as a lab's colour
timer would: a grey at the meter reading, lit by the scene illuminant (the as-shot CCT) and
seen through the camera filter, prints neutral at visual density 1.0. ``timing="lad"``
instead prints with the LAD lights (a grey under the stock's reference light neutral at
1.0), a one-light print that shows the film's colour balance: on 5219 daylight unfiltered
goes blue, on 5207 tungsten goes orange. (``"3200k"`` is the old name of ``"lad"``.) The timing ignores ``ev``,
so ``ev`` acts as an exposure error (+1 EV prints darker), as in the B&W scan;
``print_points`` trims the lights (+ = darker, 1 point = 0.025 log E). The scan is
grey-balanced the same way.

Strips: the frame is processed in row strips carrying real neighbours as margins
(effects + crystal reach), so strips and crops join (to the FFT rounding of halation).

Known limitations (Step 14): the per-pixel spectrum is formed from pixel-mean dye amounts
(a partial linearisation, Step 12); the lattice is capped at 32 × 32, coarser than the
pitch that resolves the stocks' smallest dye clouds once pixels exceed ~2 µm, which inflates
grain (Step 15 addresses colour speed and grain at large pixels).
"""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import colour, datasheet, develop_colour as dc, layers, pipeline, print_2383 as p23, render_colour, render_ref
from . import interlayer as il, stocks, units

EI = layers.EI_TUNGSTEN  # 500 (5219); each stock's own: stocks.get(film).ei
HALATION_GRID_UM = 20.0
MAX_LATTICE = 32
DATA_MAX_LOG_E = 0.98  # top of Kodak's 5219 characteristic curves (data_max_log_e(film) for others)


@lru_cache(maxsize=None)
def data_max_log_e(film: str = stocks.DEFAULT) -> float:
    """Top of the stock's characteristic curves (log10 lux-s): beyond it the tone is the model's extrapolation."""
    if film == "5219":
        return DATA_MAX_LOG_E
    c = datasheet.load_csv(stocks.get(film).data_dir / "characteristic_curves.csv")
    return float(np.round(np.max(c["log_exposure_lux_s"]), 2))


# --------------------------------------------------------------------------- pieces


def _ei(process, ei):
    return stocks.get(process.film).ei if ei is None else ei


def _cct(process, cct_k):
    return stocks.get(process.film).reference_cct if cct_k is None else cct_k


def grey_dye_amounts(process: dc.ColourProcess, ei: float | None = None, cct_k: float | None = None,
                     filter_name: str | None = None, stops=0.0) -> np.ndarray:
    """Mean negative dye amounts of uniform greys ``stops`` (scalar or array) from the meter
    reading (exposure H_m at ``ei``, default the stock's EI), lit by a blackbody at ``cct_k``
    (default the stock's reference light) and shot through ``filter_name``. Under the reference
    light with no filter this is Kodak's LAD patch.

    The grey goes through the whole effect chain (a uniform field: halation's uniform gain,
    and interlayer inhibition, which is zero only for a grey under the reference light), as a
    colour timer measures the real negative."""
    hm = pipeline.metered_exposure(_ei(process, ei))
    speed = layers.relative_speed(units.blackbody(layers.WL, _cct(process, cct_k)), layers.WL, filter_name,
                                  process.film)
    st = np.atleast_1d(np.asarray(stops, float))
    eff = np.stack([process.effective_exposure(np.broadcast_to(hm * 2.0**s * speed, (3, 3, 3)), 10.0)[1, 1]
                    for s in st])  # each grey a separate uniform field
    out = process.mean_dye_amounts(eff)
    return out[0] if np.ndim(stops) == 0 else out


def printer_for(process: dc.ColourProcess, ei: float | None = None, print_points=(0.0, 0.0, 0.0),
                cct_k: float | None = None, filter_name: str | None = None) -> p23.Printer:
    """Printer lights that print the grey of ``grey_dye_amounts`` neutral at visual density
    1.0, then trimmed by ``print_points``. Under the reference light (the default) these are
    the LAD lights."""
    return p23.lad_printer(grey_dye_amounts(process, ei, cct_k, filter_name),
                           film=process.film).trimmed(print_points)


def points_from_lad(printer: p23.Printer, process: dc.ColourProcess, ei: float | None = None) -> np.ndarray:
    """The printer's lights relative to the stock's LAD lights, in printer points."""
    ref = np.asarray(printer_for(process, ei).lights_log_e)
    return (np.asarray(printer.lights_log_e) - ref) / p23.PRINTER_POINT_LOG_E


def scan_curves(process: dc.ColourProcess, ei: float | None = None, cct_k: float | None = None,
                filter_name: str | None = None) -> list[pipeline.ScanCurve]:
    """Step 6-style scan curves for the Status M B, G, R channels: the grey of
    ``grey_dye_amounts`` (lit by ``cct_k``) at 18% in every channel, black at D-min, the
    curve's top (log E +3) at white, γ = the channel's slope over ±0.5 log E around grey."""
    g = process.halation.uniform_gain()

    def sm(amounts):
        return colour.status_m_from_amounts(amounts, film=process.film)

    d_m, d_lo, d_hi = sm(grey_dye_amounts(process, ei, cct_k, filter_name, np.array([0.0, -0.5, 0.5]) / math.log10(2)))
    d_base = sm(process.mean_dye_amounts(np.full(3, 1e-8) * g))
    d_max = sm(process.mean_dye_amounts(np.full(3, 1e3) * g))
    return [pipeline.ScanCurve(float(d_m[k]), float(d_hi[k] - d_lo[k]), float(d_base[k]), float(d_max[k]))
            for k in range(3)]


@lru_cache(maxsize=4)
def _status_m_lut(n: int = p23.LUT_N, film: str = stocks.DEFAULT) -> np.ndarray:
    """Status M B, G, R on an n³ grid of negative dye amounts over ``print_2383.NEG_RANGE``."""
    g = np.linspace(*p23.NEG_RANGE, n)
    c = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    return colour.status_m_from_amounts(c, film=film).reshape(n, n, n, 3)


def scan_image(neg_dye_amounts: np.ndarray, curves, rows_per_chunk: int = 256,
               film: str = stocks.DEFAULT) -> np.ndarray:
    """Linear sRGB-channel positive (h, w, 3) from negative dye amounts: R from the red
    density, G from green, B from blue (Status M through a 49³ lookup table)."""
    lut = _status_m_lut(film=film)
    out = np.empty(neg_dye_amounts.shape, np.float32)
    for r in range(0, out.shape[0], rows_per_chunk):
        d = p23._interp3(lut, p23.NEG_RANGE, neg_dye_amounts[r:r + rows_per_chunk])
        out[r:r + rows_per_chunk] = np.stack([curves[k].linear(d[..., k]) for k in (2, 1, 0)], axis=-1)
    return out


@dataclass(frozen=True)
class Grade:
    """An automatic lab-scanner grade, applied to sRGB-encoded scan values (0..1).

    Not physics: it stands in for the scanner operator (a Frontier/Noritsu auto grade, or
    an inversion tool's automatic conversion). Levels stretch [black, white] to [0, 1]
    identically in every channel (the colour balance stays the print-style timing), then
    an S-curve of ``strength`` (0 = levels only, 1 = full smoothstep) adds mid-tone
    contrast. Deterministic: levels come from the whole frame, so crops match it.
    """

    black: float
    white: float
    strength: float = 0.5

    def apply(self, enc: np.ndarray) -> np.ndarray:
        x = np.clip((enc - self.black) / (self.white - self.black), 0.0, 1.0)
        return (1.0 - self.strength) * x + self.strength * x * x * (3.0 - 2.0 * x)


GRADE_BLACK_PCT, GRADE_WHITE_PCT = 0.1, 99.9  # luma percentiles taken as black and white
GRADE_MAX_GAIN = 2.5  # never stretch the encoded range more than this (flat, foggy frames)
LUMA = np.array([0.2126, 0.7152, 0.0722])


def auto_grade(H: np.ndarray, process: dc.ColourProcess, curves, strength: float = 0.5,
               sample_px: int = 512) -> Grade:
    """Levels from the frame's own scan: luma percentiles of a subsampled, grain-free scan of
    the layer exposures H (the effects are skipped; they barely move the extremes)."""
    step = max(1, max(H.shape[:2]) // sample_px)
    enc = p23.srgb_encode(scan_image(process.mean_dye_amounts(H[::step, ::step]), curves, film=process.film))
    luma = enc @ LUMA
    lo, hi = np.percentile(luma, [GRADE_BLACK_PCT, GRADE_WHITE_PCT])
    span = max(hi - lo, 1.0 / GRADE_MAX_GAIN)
    mid = 0.5 * (lo + hi)
    lo, hi = max(0.0, mid - span / 2), min(1.0, mid + span / 2)
    return Grade(float(lo), float(hi), float(strength))


def _block_mean(a: np.ndarray, f: int) -> np.ndarray:
    h, w = a.shape[:2]
    H, W = -(-h // f) * f, -(-w // f) * f
    a = np.pad(a, ((0, H - h), (0, W - w), (0, 0)), mode="edge")
    return a.reshape(H // f, f, W // f, f, -1).mean(axis=(1, 3))


class CoarseHalation:
    """Halation light of a whole frame, computed on a coarse grid and read back per region."""

    def __init__(self, H: np.ndarray, halation, pixel_um: float, grid_um: float = HALATION_GRID_UM):
        self.f = max(1, int(round(grid_um / pixel_um)))
        self.active = bool(np.any(np.asarray(halation.layer_transmission) * halation.strength > 0))
        if self.active:
            Hc = _block_mean(np.asarray(H, np.float64), self.f)
            self.light = halation.apply(Hc, pixel_um * self.f) - Hc

    def region(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray | None:
        """Halation light at pixels [y0:y1, x0:x1] (bilinear from the coarse grid)."""
        if not self.active:
            return None
        if self.f == 1:
            return self.light[y0:y1, x0:x1]
        from scipy.ndimage import map_coordinates

        yy = (np.arange(y0, y1) + 0.5) / self.f - 0.5
        xx = (np.arange(x0, x1) + 0.5) / self.f - 0.5
        Y, X = np.meshgrid(yy, xx, indexing="ij")
        return np.stack([map_coordinates(self.light[..., k], [Y, X], order=1, mode="nearest")
                         for k in range(self.light.shape[-1])], axis=-1)


# --------------------------------------------------------------------------- develop


@dataclass
class ColourReport:
    source: str
    output: str
    shape: tuple[int, int]
    crop: tuple[int, int, int, int] | None
    pixel_um: float
    grain: str  # "full" (every crystal, MLX), "preview" (statistical) or "none" (mean dyes)
    lattice: int | None
    output_mode: str
    seed: int
    exposure: dict
    halation: dict
    interlayer: dict
    printer: dict | None
    grade: dict | None
    frac_above_datasheet: float  # pixels with a layer's effective exposure above the curves' top
    seconds: float
    # wall seconds: exposure maps, setup (halation, timing), strips_wall, write; and effects,
    # develop and output (print/scan) summed over strips, which may run in parallel
    stage_seconds: dict

    def as_json(self) -> str:
        return json.dumps(asdict(self), indent=1, default=str)


def develop(img, out_path, *, process: dc.ColourProcess | None = None, ei: float | None = None, ev: float = 0.0,
            seed: int = 0, binning: int = 1, crop: tuple[int, int, int, int] | None = None,
            film_long_edge_mm: float = pipeline.FILM_LONG_EDGE_MM, output: str = "print",
            print_points=(0.0, 0.0, 0.0), timing: str = "scene", viewing: p23.Viewing | None = None,
            grade: float | None = None,
            grain: bool | str = True, filter_name: str | None = None,
            jpeg_path=None, strip_rows: int = 256, log=print) -> ColourReport:
    """Develop ``img`` on the process's negative (default: 5219 in the default look), print it
    on 2383 (or scan it) and write a 16-bit RGB TIFF. ``ei`` defaults to the stock's rating.

    viewing: how the print is seen (``print_2383.SCREEN`` by default: the dark theatre
    carried to a dim room, no flare; ``THEATRE`` is the bare print).
    grade: with ``output="scan"``, an automatic lab-scanner grade of this S-curve strength
    (0..1; see ``Grade``), or None for the plain scan.
    grain: "full" (or True) renders every crystal on MLX; "preview" draws statistical grain
    with each layer's exact box-pixel covariance (``preview``, seconds per frame); "none"
    (or False) uses the mean dye amounts.
    """
    import tifffile

    t0 = time.perf_counter()
    if output not in ("print", "scan"):
        raise ValueError(f"output must be 'print' or 'scan', not {output!r}")
    grain = {True: "full", False: "none"}.get(grain, grain)
    if grain not in ("full", "preview", "none"):
        raise ValueError(f"grain must be 'full', 'preview' or 'none', not {grain!r}")
    process = default_process() if process is None else process
    stock = process.stock
    film = process.film
    ei = _ei(process, ei)
    top = data_max_log_e(film)
    viewing = p23.SCREEN if viewing is None else viewing
    stages = dict.fromkeys(("exposure", "setup", "effects", "develop", "output", "strips_wall", "write"), 0.0)
    tick = time.perf_counter()

    def lap(stage):
        nonlocal tick
        now = time.perf_counter()
        stages[stage] += now - tick
        tick = now

    H, info = layers.layer_exposure_maps(img, ei=ei, ev=ev, filter_name=filter_name, binning=binning, film=film)
    full_h, full_w = H.shape[:2]
    pixel_um = film_long_edge_mm * 1000.0 / max(full_h, full_w)
    x0, y0, w, h = crop if crop else (0, 0, full_w, full_h)
    if not (0 <= x0 and 0 <= y0 and x0 + w <= full_w and y0 + h <= full_h and w > 0 and h > 0):
        raise ValueError(f"crop {crop} outside the {full_w} x {full_h} frame")
    lap("exposure")
    lattice = None
    if grain == "full":
        lattice = min(MAX_LATTICE, max(1, math.ceil(pixel_um / render_colour.resolving_lattice_um(stock) - 1e-9)))
    log(f"{img.metadata.get('source', '?')} on {stocks.get(film).name}: {full_w} x {full_h} px at {pixel_um:.2f} µm/px; "
        f"illuminant {info['cct_k']:.0f} K; meter {info['metered_lux_s']:.4g} lux-s at EI {ei:g}"
        f"{f', {ev:+g} EV' if ev else ''}; rendering {w} x {h} px, "
        + {"full": f"grain (lattice {lattice} x {lattice})", "preview": "statistical preview grain",
           "none": "mean dyes (no grain)"}[grain])

    halo = CoarseHalation(H, process.halation, pixel_um)
    m_fx = max(s.margin_px(pixel_um) for s in process.spreads) + process.interlayer.margin_px(pixel_um)
    m_gr = max(render_ref.exposure_margin_px(layer, stock.time_min, pixel_um, "lattice")
               for layer in stock.layers) if grain == "full" else 0
    if timing == "3200k":
        timing = "lad"  # the old name (5219's reference light is 3200 K)
    if timing not in ("scene", "lad"):
        raise ValueError(f"timing must be 'scene' or 'lad', not {timing!r}")
    printer = curves = None
    if output == "print":
        if timing == "scene":
            printer = printer_for(process, ei, print_points, info["cct_k"], filter_name)
        else:
            printer = printer_for(process, ei, print_points)
        pts = points_from_lad(printer, process, ei)
        log(f"  printer lights (log E) {np.round(printer.lights_log_e, 3).tolist()}: "
            f"{'timed to the scene' if timing == 'scene' else f'LAD ({stocks.get(film).reference_cct:.0f} K)'}"
            f"{f' + trims {tuple(print_points)}' if any(print_points) else ''}; "
            f"B/G/R {pts[0]:+.0f} / {pts[1]:+.0f} / {pts[2]:+.0f} points from the LAD lights; "
            f"viewed: {viewing.name} (flare {viewing.flare:g}, surround γ {viewing.surround_gamma:.3g})")
    else:
        curves = scan_curves(process, ei, info["cct_k"], filter_name) if timing == "scene" else scan_curves(process, ei)
    graded = None
    if grade is not None:
        if output != "scan":
            raise ValueError("grade applies to the scan output")
        graded = auto_grade(H, process, curves, grade)
        log(f"  grade: levels {graded.black:.3f}–{graded.white:.3f} (sRGB), S-curve {graded.strength:g}")
    # build the lookup tables once here, not in every strip thread at once
    if printer:
        p23._neg_lut(film=film)
        p23._print_lut()
    else:
        _status_m_lut(film=film)
    lap("setup")

    out = np.empty((h, w, 3), np.uint16)

    def strip(r0):
        """Develop and print rows r0 … r1 of the crop; returns (r0, r1, pixels above the
        data, per-stage seconds). Pure given r0, so strips may run in any order."""
        r1 = min(h, r0 + strip_rows)
        st = dict.fromkeys(("effects", "develop", "output"), 0.0)
        tt = time.perf_counter()
        # exposure for the strip, the crystals' reach around it, and the effects' margin
        gy0, gy1 = max(0, y0 + r0 - m_gr), min(full_h, y0 + r1 + m_gr)
        gx0, gx1 = max(0, x0 - m_gr), min(full_w, x0 + w + m_gr)
        sy0, sy1 = max(0, gy0 - m_fx), min(full_h, gy1 + m_fx)
        sx0, sx1 = max(0, gx0 - m_fx), min(full_w, gx1 + m_fx)
        eff = process.effective_exposure(H[sy0:sy1, sx0:sx1], pixel_um,
                                         halation_light=halo.region(sy0, sy1, sx0, sx1))
        eff = eff[gy0 - sy0:gy1 - sy0, gx0 - sx0:gx1 - sx0]
        off = (y0 + r0 - gy0, x0 - gx0)
        core = eff[off[0]:off[0] + r1 - r0, off[1]:off[1] + w]
        above = int(np.count_nonzero(core.max(axis=-1) > 10.0**top))
        st["effects"] += time.perf_counter() - tt
        tt = time.perf_counter()
        if grain == "full":
            dyes = render_colour.render(eff, stock, pixel_um, shape=(r1 - r0, w), exposure_offset=off,
                                        origin_px=(y0 + r0, x0), seed=seed, lattice=lattice).dye_amounts
        elif grain == "preview":
            dyes = render_colour.render(core, stock, pixel_um, origin_px=(y0 + r0, x0), seed=seed,
                                        backend="preview", lattice=None).dye_amounts
        else:
            dyes = process.mean_dye_amounts(core)
        st["develop"] += time.perf_counter() - tt
        tt = time.perf_counter()
        lin = p23.print_image(dyes, printer, viewing=viewing) if printer else scan_image(dyes, curves, film=film)
        enc = p23.srgb_encode(lin)
        if graded:
            enc = graded.apply(enc)
        out[r0:r1] = np.round(enc * 65535.0).astype(np.uint16)
        st["output"] += time.perf_counter() - tt
        return r0, r1, above, st

    # MLX renders on the calling thread; otherwise strips run in parallel (scipy filters
    # and most NumPy work release the GIL). The output doesn't depend on scheduling.
    workers = 1 if grain == "full" else max(1, min(pipeline.PIPELINE_THREADS, os.cpu_count() or 1))
    n_above = 0
    with ThreadPoolExecutor(workers) as pool:
        mapper = map if workers == 1 else pool.map
        for r0, r1, above, st in mapper(strip, range(0, h, strip_rows)):
            n_above += above
            for k, v in st.items():
                stages[k] += v
            log(f"  rows {r1}/{h}  ({time.perf_counter() - t0:.0f} s)")
    stages["strips_wall"] = time.perf_counter() - tick
    tick = time.perf_counter()

    report = ColourReport(
        source=str(img.metadata.get("source", "")), output=str(out_path), shape=(h, w),
        crop=tuple(crop) if crop else None, pixel_um=pixel_um, grain=grain, lattice=lattice, output_mode=output,
        seed=seed, exposure=info, halation=asdict(process.halation),
        interlayer=dict(matrix=np.asarray(process.interlayer.matrix).tolist(), sigma_um=process.interlayer.sigma_um,
                        strength=process.interlayer.strength),
        printer=dict(lights_log_e=list(printer.lights_log_e), timing=timing,
                     print_points=list(map(float, np.broadcast_to(print_points, 3))),
                     points_from_lad=points_from_lad(printer, process, ei).tolist(), viewing=asdict(viewing))
        if printer else None,
        grade=asdict(graded) if graded else None,
        frac_above_datasheet=n_above / (h * w), seconds=0.0, stage_seconds=stages)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(out_path, out, photometric="rgb", description=report.as_json(), metadata=None,
                     resolution=(10000.0 / pixel_um, 10000.0 / pixel_um), resolutionunit="CENTIMETER")
    if jpeg_path:
        from PIL import Image

        Image.fromarray(np.round(out / 257.0).astype(np.uint8)).save(jpeg_path, quality=95)
    lap("write")
    report.seconds = time.perf_counter() - t0
    log(f"  stages: " + ", ".join(f"{k} {v:.1f} s" for k, v in stages.items()))
    log(f"  wrote {out_path}{f' and {jpeg_path}' if jpeg_path else ''}; {report.frac_above_datasheet:.1%} of "
        f"pixels above the datasheet range (log E > {top}); {report.seconds:.0f} s")
    return report


# The default look (decided 2026-12-19, the user's choice after Step 15): the Kodak-gap
# interlayer preset, rem-jet removed (CineStill-style) and halation × 4. Plain 5219 as
# Kodak sells it is make_process() / develop.py --remjet --halation-strength 1 --interlayer off.
DEFAULT_LOOK = dict(interlayer="kodak", remjet=False, halation_strength=4.0)


def default_process(spreads: bool = True, film: str = stocks.DEFAULT) -> dc.ColourProcess:
    """The process ``develop`` and ``develop.py`` use unless told otherwise (5219 by default)."""
    return make_process(**DEFAULT_LOOK, spreads=spreads, film=film)


def make_process(interlayer: str = "off", remjet: bool = True, halation_strength: float = 1.0,
                 spreads: bool = True, film: str = stocks.DEFAULT) -> dc.ColourProcess:
    """A colour negative process with the CLI's switches; with no switches, the stock as
    Kodak sells it (rem-jet on, no interlayer preset, halation × 1). See ``DEFAULT_LOOK``
    for the pipeline's default."""
    from . import halation as hal

    halation = (hal.REMJET if remjet else hal.REMJET_REMOVED)
    if halation_strength != 1.0:
        from dataclasses import replace

        halation = replace(halation, strength=halation_strength)
    process = dc.load(film, halation=halation, spreads=spreads)
    if interlayer == "kodak":
        process = process.with_(interlayer=il.kodak_gap_preset(process.stock))
    elif interlayer != "off":
        raise ValueError(f"interlayer must be 'off' or 'kodak', not {interlayer!r}")
    return process
