"""Step 12: colour step wedge and granularity, rendered on the GPU, against the analytic model.

1. Wedge: for each of the three layers, renders uniform patches from log E −3.5 to +0.5
   (independent seeds) and compares each patch's macro dye density (−log10 of the mean
   layer transmittance, with a block standard error) with ``model.density``. The same
   renders are re-scored against wrong models: plain overlapping clouds (no coupler
   starvation), no fog grains, and thresholds ±3%.
2. Granularity: renders neutral patches at a few exposures with a lattice that resolves
   the smallest dye clouds (``render_colour.resolving_lattice_um``) and measures σ_D
   through Kodak's 48 µm aperture (``measure.aperture_granularity``):
   - each layer's dye amount, against the exact ``model.rms_granularity_at``;
   - Status M per pixel, against ``colour.channel_granularity`` (exact at the level of
     points; per-pixel spectra from pixel-mean dye amounts sit between it and the
     linearised Jacobian form).

Writes out/step12/wedge.csv and out/step12/granularity.csv (out/<film>/ for other stocks)
and prints the summaries.
Needs MLX. Usage: python scripts/step_wedge_colour.py [--film 5219|5207] [--wedge-only | --grain-only]
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import chi2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from filmsim import colour, develop_colour, fit_colour, measure, model, render_colour, render_mlx, stocks  # noqa: E402

OUT = REPO / "out" / "step12"  # out/<film> for stocks other than 5219 (set in main)
STEPS = np.round(np.arange(-3.5, 0.5 + 1e-9, 0.25), 2)
PIXEL_UM, SHAPE = 6.0, (256, 256)
GRAIN_LOG_E = (-3.0, -2.3, -1.6, -0.8, 0.0)
GRAIN_PIXEL_UM, GRAIN_SHAPE = 2.0, (768, 768)


def wrong_models(layer):
    dev = layer.developments[0]
    yield "overlapping clouds add (no coupler starvation)", dataclasses.replace(
        layer, developments=(dataclasses.replace(dev, coverage_density=()),))
    yield "no fog grains", dataclasses.replace(layer, developments=(dataclasses.replace(dev, fog_fraction=()),))
    for f in (0.97, 1.03):
        yield f"thresholds x {f}", dataclasses.replace(layer, developments=(dataclasses.replace(
            dev, threshold_median=tuple(k * f for k in dev.threshold_median)),))


def wedge(stock):
    rows = []
    t0 = time.time()
    for j, k in enumerate(colour.LAYERS):
        layer = stock.layers[j]
        for i, le in enumerate(STEPS):
            r = render_mlx.render(10**le, layer, stock.time_min, PIXEL_UM, shape=SHAPE,
                                  seed=render_colour.layer_seed(52_000 + i, j))
            m = measure.patch_density(r.transmittance)
            rows.append((k, float(le), m.density, m.stderr))
        print(f"  {k} layer rendered ({time.time() - t0:.0f} s)", flush=True)
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "wedge.csv", "w", newline="") as f:
        csv.writer(f).writerows([("layer", "log_exposure", "density", "stderr"), *rows])

    def score(get_layer):
        z = []
        for k, le, d, se in rows:
            j = colour.LAYERS.index(k)
            z.append((d - float(model.density(np.array([le]), get_layer(j), stock.time_min, 64)[0])) / se)
        z = np.array(z)
        return float(np.sum(z**2)), len(z), z

    c2, n, z = score(lambda j: stock.layers[j])
    print(f"wedge: chi2 = {c2:.1f} / {n} (p = {chi2.sf(c2, n):.2f}); max |z| {np.abs(z).max():.2f}; "
          f"typical |error| {np.median(np.abs(z) * np.array([r[3] for r in rows])):.4f} D")
    names = [name for name, _ in wrong_models(stock.layers[0])]
    for w, name in enumerate(names):
        c2w, _, _ = score(lambda j: list(wrong_models(stock.layers[j]))[w][1])
        print(f"  wrong model '{name}': chi2 = {c2w:.0f} (p = {chi2.sf(c2w, n):.1e})")
    return rows


def granularity(stock):
    lat_um = render_colour.resolving_lattice_um(stock)
    lattice = int(np.ceil(GRAIN_PIXEL_UM / lat_um - 1e-9))
    print(f"granularity, 48 µm aperture, rendered vs analytic (lattice {lattice}, pitch {GRAIN_PIXEL_UM / lattice:.3f} µm)")
    rows = []
    for i, le in enumerate(GRAIN_LOG_E):
        r = render_colour.render(np.full(3, 10**le), stock, GRAIN_PIXEL_UM, shape=GRAIN_SHAPE, seed=61_000 + i,
                                 lattice=lattice)
        g_layer = [measure.aperture_granularity(r.layer_transmittance[..., k], GRAIN_PIXEL_UM) for k in range(3)]
        a_layer = colour.layer_granularity(le, stock, n_quad=48, n_d=4001)
        dm = r.status_m()
        g_ch = [measure.aperture_granularity(10.0 ** -dm[..., c], GRAIN_PIXEL_UM) for c in range(3)]
        a_ch = colour.channel_granularity(le, stock, n_quad=48, n_d=801)
        for kind, gs, an in (("layer", g_layer, a_layer), ("status_m", g_ch, a_ch)):
            print(f"  log E {le:+.1f} {kind:8s}: " + "  ".join(
                f"{k} {g.sigma_d * 1000:6.2f} ± {g.stderr * 1000:4.2f} ({a * 1000:6.2f})"
                for k, g, a in zip(colour.LAYERS, gs, an)), flush=True)
            rows += [dict(log_exposure=le, kind=kind, layer=k, rendered=g.sigma_d, stderr=g.stderr, analytic=float(a))
                     for k, g, a in zip(colour.LAYERS, gs, an)]
    for kind in ("layer", "status_m"):
        z = np.array([(x["rendered"] - x["analytic"]) / x["stderr"] for x in rows if x["kind"] == kind])
        rel = np.array([x["rendered"] / x["analytic"] - 1 for x in rows if x["kind"] == kind])
        print(f"  {kind}: chi2 = {np.sum(z**2):.1f} / {z.size} (p = {chi2.sf(np.sum(z**2), z.size):.2f}); "
              f"rendered / analytic − 1: mean {100 * rel.mean():+.1f}%, range {100 * rel.min():+.1f}…{100 * rel.max():+.1f}%")
    out = OUT / "granularity.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--film", default="5219", choices=sorted(stocks.NEGATIVES))
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--wedge-only", action="store_true")
    g.add_argument("--grain-only", action="store_true")
    args = ap.parse_args()
    stock = fit_colour.from_json(develop_colour.stock_json(args.film))
    if args.film != "5219":
        OUT = REPO / "out" / args.film
    if not args.grain_only:
        wedge(stock)
    if not args.wedge_only:
        granularity(stock)


if __name__ == "__main__":
    main()
