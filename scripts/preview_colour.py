#!/usr/bin/env python
"""Step 15 check: the three-layer statistical preview against MLX renders and the model.

    python scripts/preview_colour.py               # 5219 → docs/images/step15_preview_grain.png
    python scripts/preview_colour.py --film 5207   # → docs/images/preview_grain_5207.png

(a) 48 µm granularity per layer vs log exposure: the analytic Boolean model
    (``model.rms_granularity_at``), the preview (box pixels) and MLX renders at a
    resolving lattice (2 µm/px; 5219: L = 30, pitch 0.067 µm).
(b) Pixel density noise at a full-frame ProRAW pixel (4.46 µm): the analytic box pixel,
    the preview, and MLX at the lattice the full render uses there (32 × 32, pitch
    0.14 µm), which does not resolve the smallest dye clouds and inflates the noise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from filmsim import develop_colour as dc, measure, model, preview, render_colour as rc, stocks  # noqa: E402

LN10 = np.log(10.0)
COLOURS = ("#2f6fd0", "#2e9e4f", "#d0453a")  # B, G, R layers
NAMES = ("blue-sensitive (yellow dye)", "green-sensitive (magenta dye)", "red-sensitive (cyan dye)")


def granularity_series(stock, backend, les, pix, n, seeds, lattice):
    out = []
    for le in les:
        g = []
        for s in seeds:
            r = rc.render(np.full(3, 10.0**le), stock, pix, shape=(n, n), seed=s, backend=backend, lattice=lattice)
            g.append([measure.aperture_granularity(r.layer_transmittance[..., k].astype(float), pix).sigma_d
                      for k in range(3)])
        g = np.array(g)
        out.append((g.mean(axis=0), g.std(axis=0, ddof=1) / np.sqrt(len(seeds))))
        print(f"  {backend} log E {le:+.2f}: " + "  ".join(f"{m:.4f}±{e:.4f}" for m, e in zip(*out[-1])), flush=True)
    return np.array([m for m, _ in out]), np.array([e for _, e in out])


def pixel_noise(stock, backend, les, pix, n, seed, lattice):
    out = []
    for le in les:
        r = rc.render(np.full(3, 10.0**le), stock, pix, shape=(n, n), seed=seed, backend=backend, lattice=lattice)
        out.append(r.dye_amounts.reshape(-1, 3).std(axis=0))
    return np.array(out)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import argparse
    import math

    ap = argparse.ArgumentParser()
    ap.add_argument("--film", default="5219", choices=sorted(stocks.NEGATIVES))
    film = ap.parse_args().film
    stock = dc.load(film).stock
    t = stock.time_min
    ref = f"{stocks.get(film).reference_cct:.0f} K"
    lat = math.ceil(2.0 / rc.resolving_lattice_um(stock) - 1e-9)  # 5219: 30
    fine = np.linspace(-3.8, 0.8, 47)
    les = np.array([-3.5, -2.5, -1.6, -0.75, 0.25])

    print("(a) 48 µm granularity at 2 µm/px")
    ana = np.array([[model.rms_granularity_at(le, layer, t) for layer in stock.layers] for le in fine])
    pre, pre_se = granularity_series(stock, "preview", les, 2.0, 384, range(100, 112), None)
    print(f"  MLX lattice {lat} (pitch {2.0 / lat:.3f} µm)")
    mlx, mlx_se = granularity_series(stock, "mlx", les, 2.0, 384, range(200, 203), lat)
    want = np.array([[model.rms_granularity_at(le, layer, t) for layer in stock.layers] for le in les])
    print("  preview / model: " + np.array2string(pre / want, precision=3))
    print("  MLX / model:     " + np.array2string(mlx / want, precision=3))

    print("(b) pixel noise at 4.46 µm/px")
    pix = 4.46
    box = []
    for le in fine:
        row = []
        for layer in stock.layers:
            T, cov = preview.pixel_covariance(le, layer, t, pix, None, reach_um=preview.box_reach_um(layer, t))
            R = cov.shape[0] // 2
            row.append(np.sqrt(np.log1p(cov[R, R] / T**2)) / LN10)  # sd of the log-normal's density
        box.append(row)
    box = np.array(box)
    pre_px = pixel_noise(stock, "preview", les, pix, 256, 7, None)
    mlx_px = pixel_noise(stock, "mlx", les, pix, 192, 7, 32)
    want_px = np.array([np.interp(les, fine, box[:, k]) for k in range(3)]).T
    print("  preview / box: " + np.array2string(pre_px / want_px, precision=3))
    print("  MLX L=32 / box: " + np.array2string(mlx_px / want_px, precision=3))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for k in range(3):
        c = COLOURS[k]
        ax[0].plot(fine, 1000 * ana[:, k], color=c, lw=1.5, label=NAMES[k])
        ax[0].errorbar(les - 0.04, 1000 * pre[:, k], 1000 * pre_se[:, k], fmt="o", ms=5, color=c, mfc="white")
        ax[0].errorbar(les + 0.04, 1000 * mlx[:, k], 1000 * mlx_se[:, k], fmt="s", ms=5, color=c)
        ax[1].plot(fine, box[:, k], color=c, lw=1.5)
        ax[1].plot(les - 0.04, pre_px[:, k], "o", ms=5, color=c, mfc="white")
        ax[1].plot(les + 0.04, mlx_px[:, k], "s", ms=5, color=c)
    ax[0].plot([], [], "o", color="0.3", mfc="white", label="preview (box pixels)")
    ax[0].plot([], [], "s", color="0.3", label=f"MLX, lattice {2.0 / lat:.3f} µm")
    ax[0].set(xlabel=f"log layer exposure ({ref} lux-s)", ylabel="48 µm RMS granularity × 1000 (dye amount)",
              title="(a) granularity: model (lines), preview, every crystal")
    ax[0].legend(fontsize=8, frameon=False)
    ax[1].plot([], [], "-", color="0.3", label="model, box pixel")
    ax[1].plot([], [], "o", color="0.3", mfc="white", label="preview")
    ax[1].plot([], [], "s", color="0.3", label="MLX, 32 × 32 lattice (full render)")
    ax[1].set(xlabel=f"log layer exposure ({ref} lux-s)", ylabel="pixel σ (dye amount)",
              title="(b) pixel noise at 4.46 µm/px (48 MP ProRAW)")
    ax[1].legend(fontsize=8, frameon=False)
    for a in ax:
        a.grid(alpha=0.25)
    out = ROOT / ("docs/images/step15_preview_grain.png" if film == "5219" else f"docs/images/preview_grain_{film}.png")
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
