"""Step 7: fit the emulsion spread to Kodak's MTF and check it with rendered sine waves.

1. Fits filmsim.spread (scattering × adjacency) to data/double_x_5222/mtf.csv and
   writes data/double_x_5222/mtf_fit.json.
2. Renders sine-wave exposures through the fitted spread with the MLX renderer and
   measures the response the way Kodak does (filmsim.measure.sine_modulation).
3. Plots datasheet, fit and rendered measurements: docs/images/mtf_5222.png.

Usage: python scripts/mtf_5222.py   (needs MLX for step 2)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from filmsim import datasheet, fit, measure, model, pipeline, spread  # noqa: E402

TIME = 6.5  # MTF conditions: recommended control gamma (H-1-5222 p.2)
NET_DENSITY = 1.0  # mean exposure level of the test patterns (the datasheet does not state one)
MOD = 0.3  # input exposure modulation
PIXEL_UM = 0.5
HEIGHT_UM = 1000.0
FREQS = [2.5, 5, 10, 20, 25, 40, 50, 80, 100]  # whole number of 0.5 µm pixels per period
SEEDS = (1, 2, 3)
OUT_JSON = datasheet.DATA_DIR / "double_x_5222" / "mtf_fit.json"


def load_mtf():
    d = datasheet.load_csv(datasheet.DATA_DIR / "double_x_5222" / "mtf.csv")
    return np.asarray(d["frequency_cycles_per_mm"], float), np.asarray(d["response_percent"], float) / 100


def inverse_curve(stock, t):
    le = np.arange(-4.0, 1.0, 0.0005)
    D = model.density(le, stock, t, 64)
    return lambda d: np.interp(d, D, le)


def measure_rendered(sp, stock):
    from filmsim import render_mlx

    h0 = 10 ** model.log_exposure_for_net_density(NET_DENSITY, stock, TIME)
    inv = inverse_curve(stock, TIME)
    out = {}
    for f in FREQS:
        period_px = 1000.0 / (f * PIXEL_UM)
        n_per = max(1, int(np.ceil(400.0 / (period_px * PIXEL_UM))))
        w = int(round(period_px * n_per))
        x = (np.arange(w) + 0.5) * PIXEL_UM * 1e-3
        H = np.tile(h0 * (1 + MOD * np.sin(2 * np.pi * f * x)), (int(HEIGHT_UM / PIXEL_UM), 1))
        He = sp.apply(H, PIXEL_UM, mode="wrap")
        r = [measure.sine_modulation(render_mlx.render(He, stock, TIME, PIXEL_UM, seed=s).transmittance,
                                     PIXEL_UM, f, inv) / MOD for s in SEEDS]
        out[f] = (float(np.mean(r)), float(np.std(r, ddof=1) / np.sqrt(len(r))))
        print(f"  {f:6.1f} c/mm: rendered {100 * out[f][0]:6.1f} ± {100 * out[f][1]:.1f}%   "
              f"fit {100 * sp.mtf(f):6.1f}%", flush=True)
    return out


def main():
    f, m = load_mtf()
    sp, err = spread.fit_mtf(f, m)
    print(f"fit: scatter σ {np.round(sp.scatter_sigma_um, 3)} µm, weights {np.round(sp.scatter_weight, 3)}; "
          f"adjacency gain {sp.adjacency_gain:.3f}, σ {sp.adjacency_sigma_um:.1f} µm; "
          f"max error {100 * err['max_rel_error']:.1f}%, rms {100 * err['rms_rel_error']:.1f}%")
    sp.to_json(OUT_JSON, {
        "model": "filmsim.spread: MTF = sum_i w_i exp(-2 pi^2 s_i^2 f^2) * (1 + a (1 - exp(-2 pi^2 s_a^2 f^2)))",
        "fitted_to": "double_x_5222/mtf.csv (H-1-5222, Modulation-Transfer Function Curves, p.2)",
        "conditions": "tungsten exposure; D-96 at 21 C to recommended control gamma (6.5 min); diffuse visual",
        "fit_range_cpmm": [float(f.min()), float(f.max())],
        "fit_error": err,
        "generated_by": "scripts/mtf_5222.py",
    })
    stock = fit.from_json(pipeline.TONE_FIT_JSON)
    measured = measure_rendered(sp, stock)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ff = np.geomspace(1, 200, 300)
    ax.plot(f, 100 * m, color="0.2", lw=3, alpha=0.35, label="Kodak datasheet (digitized)")
    ax.plot(ff, 100 * sp.mtf(ff), color="#4C78A8", lw=1.5, label="fitted spread: scattering × adjacency")
    ax.plot(ff, 100 * sp.scatter_mtf(ff), color="#4C78A8", lw=1, ls="--", label="scattering only")
    fm = np.array(list(measured))
    ax.errorbar(fm, [100 * measured[k][0] for k in fm], [100 * measured[k][1] for k in fm], fmt="o",
                color="#E45756", ms=5, capsize=2, label="rendered sine waves (MLX, measured)")
    ax.set(xscale="log", yscale="log", xlabel="spatial frequency (cycles/mm)", ylabel="response (%)",
           xlim=(1, 200), ylim=(5, 200), title="Double-X 5222 MTF, 6½ min D-96")
    ax.set_yticks([5, 10, 20, 30, 50, 70, 100, 150, 200], ["5", "10", "20", "30", "50", "70", "100", "150", "200"])
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200], ["1", "2", "5", "10", "20", "50", "100", "200"])
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    out = REPO / "docs" / "images" / "mtf_5222.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {OUT_JSON.relative_to(REPO)} and {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
