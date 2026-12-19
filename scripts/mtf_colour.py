"""Step 12: fit each colour layer's spread to Kodak's R/G/B MTF and check it with rendered sine waves.

1. Fits filmsim.spread (scattering × adjacency) to each curve of
   data/<stock>/mtf.csv and writes data/<stock>/mtf_fit.json.
   Kodak measured Status M channels; each channel's density is mostly its own layer's
   dye (Status M Jacobian diagonal 0.85–0.90), so channel k's MTF is used as layer k's.
2. Renders sine-wave exposures through each layer's spread on the GPU, at midscale
   (log E −1.6; the datasheet does not state a level), and measures them Kodak's way:
   slit-averaged transmittance → layer density → effective exposure → modulation.
3. Plots datasheet, fits and rendered measurements: docs/images/mtf_<film>.png.

Usage: python scripts/mtf_colour.py [--film 5219|5207] [--no-render | --plot-only]   (rendering needs MLX)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from filmsim import colour, datasheet, develop_colour, fit_colour, measure, model, spread, stocks  # noqa: E402

LOG_E = -1.6  # mean exposure of the test patterns (midscale)
MOD = 0.3
PIXEL_UM = 0.5
HEIGHT_UM = 600.0
FREQS = [2.5, 10, 25, 50, 80]  # whole number of 0.5 µm pixels per period
SEEDS = (1, 2, 3)
FILM = "5219"  # set by --film


def out_json():
    return stocks.get(FILM).data_dir / "mtf_fit.json"


def load_mtf():
    d = datasheet.load_csv(stocks.get(FILM).data_dir / "mtf.csv")
    return {k: (np.asarray(d["frequency_cycles_per_mm"][d["layer"] == k], float),
                np.asarray(d["response_percent"][d["layer"] == k], float) / 100) for k in colour.LAYERS}


def fit_all():
    out = {}
    for k, (f, m) in load_mtf().items():
        out[k] = spread.fit_mtf(f, m)
    return out


def save(fits):
    st = stocks.get(FILM)
    light = {3200.0: "3200 K tungsten", 5500.0: "5500 K daylight"}[st.reference_cct]
    doc = {"model": "filmsim.spread per layer: MTF = sum_i w_i exp(-2 pi^2 s_i^2 f^2) * "
                    "(1 + a (1 - exp(-2 pi^2 s_a^2 f^2)))",
           "fitted_to": f"{st.directory}/mtf.csv (H-1-{FILM}, Modulation-Transfer Function Curves, p.3)",
           "conditions": f"{light}; ECN-2; Status M channels, used as the layers' MTFs",
           "generated_by": f"scripts/mtf_colour.py --film {FILM}", "layers": {}}
    for k, (sp, err) in fits.items():
        doc["layers"][k] = {"scatter_sigma_um": list(map(float, sp.scatter_sigma_um)),
                            "scatter_weight": list(map(float, sp.scatter_weight)),
                            "adjacency_gain": float(sp.adjacency_gain),
                            "adjacency_sigma_um": float(sp.adjacency_sigma_um), "fit_error": err}
    out_json().write_text(json.dumps(doc, indent=2) + "\n")


def load_spreads(path: Path | None = None) -> dict[str, spread.Spread]:
    return dict(zip(colour.LAYERS, develop_colour.load_spreads(path or out_json())))


def measure_rendered(spreads, stock):
    from filmsim import render_mlx

    le = np.arange(-4.0, 1.0, 0.0005)
    out = {}
    for j, k in enumerate(colour.LAYERS):
        layer = stock.layers[j]
        dens = model.density(le, layer, stock.time_min, 64)
        inv = lambda d, dens=dens: np.interp(d, dens, le)  # noqa: E731
        out[k] = {}
        for f in FREQS:
            period_px = 1000.0 / (f * PIXEL_UM)
            n_per = max(1, int(np.ceil(400.0 / (period_px * PIXEL_UM))))
            w = int(round(period_px * n_per))
            x = (np.arange(w) + 0.5) * PIXEL_UM * 1e-3
            H = np.tile(10**LOG_E * (1 + MOD * np.sin(2 * np.pi * f * x)), (int(HEIGHT_UM / PIXEL_UM), 1))
            He = spreads[k].apply(H, PIXEL_UM, mode="wrap")
            r = [measure.sine_modulation(render_mlx.render(He, layer, stock.time_min, PIXEL_UM,
                                                           seed=1000 * j + s).transmittance, PIXEL_UM, f, inv) / MOD
                 for s in SEEDS]
            out[k][f] = (float(np.mean(r)), float(np.std(r, ddof=1) / np.sqrt(len(r))))
            print(f"  {k} {f:5.1f} c/mm: rendered {100 * out[k][f][0]:6.1f} ± {100 * out[k][f][1]:.1f}%   "
                  f"fit {100 * spreads[k].mtf(f):6.1f}%", flush=True)
    return out


COLOURS = {"B": "#3B6FD4", "G": "#2E9E5B", "R": "#D2453A"}


def fig_path():
    return REPO / "docs" / "images" / f"mtf_{FILM}.png"


def plot():
    """Datasheet, fitted spread and rendered points per layer, from mtf_fit.json."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    doc = json.loads(out_json().read_text())
    spreads = load_spreads()
    rendered = doc.get("rendered_check", {}).get("response", {})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    ff = np.geomspace(1, 200, 300)
    for ax, (k, (f, m)) in zip(axes, load_mtf().items()):
        c = COLOURS[k]
        ax.plot(f, 100 * m, color="0.2", lw=3, alpha=0.3, label="Kodak datasheet (digitized)")
        ax.plot(ff, 100 * spreads[k].mtf(ff), color=c, lw=1.5, label="fitted: scattering × adjacency")
        ax.plot(ff, 100 * spreads[k].scatter_mtf(ff), color=c, lw=1, ls="--", label="scattering only")
        if k in rendered:
            fr = np.array([float(x) for x in rendered[k]])
            v = np.array(list(rendered[k].values()))
            ax.errorbar(fr, 100 * v[:, 0], 100 * v[:, 1], fmt="o", color="0.15", mfc="white", ms=5, capsize=2,
                        label="rendered sine waves (MLX)")
        err = doc["layers"][k]["fit_error"]
        ax.set(xscale="log", yscale="log", xlabel="spatial frequency (cycles/mm)", xlim=(1, 200), ylim=(5, 200),
               title=f"{ {'B': 'blue', 'G': 'green', 'R': 'red'}[k]} layer (fit RMS {100 * err['rms_rel_error']:.1f}%)")
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200], ["1", "2", "5", "10", "20", "50", "100", "200"])
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_yticks([5, 10, 20, 30, 50, 70, 100, 150, 200], ["5", "10", "20", "30", "50", "70", "100", "150", "200"])
    axes[0].set_ylabel("response (%)")
    axes[0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle(f"{stocks.get(FILM).name.replace('KODAK ', '')} MTF per layer, ECN-2", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_path(), dpi=130)
    print("wrote", fig_path().relative_to(REPO))


def main():
    global FILM
    ap = argparse.ArgumentParser()
    ap.add_argument("--film", default="5219", choices=sorted(stocks.NEGATIVES))
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from mtf_fit.json")
    args = ap.parse_args()
    FILM = args.film
    if args.plot_only:
        plot()
        return
    fits = fit_all()
    for k, (sp, err) in fits.items():
        print(f"{k}: scatter σ {np.round(sp.scatter_sigma_um, 2)} µm, weights {np.round(sp.scatter_weight, 2)}; "
              f"adjacency {sp.adjacency_gain:.3f}, σ {sp.adjacency_sigma_um:.1f} µm; "
              f"max {100 * err['max_rel_error']:.1f}%, rms {100 * err['rms_rel_error']:.1f}%")
    save(fits)
    if not args.no_render:
        rendered = measure_rendered({k: v[0] for k, v in fits.items()}, fit_colour.from_json(develop_colour.stock_json(FILM)))
        doc = json.loads(out_json().read_text())
        doc["rendered_check"] = {"log_exposure": LOG_E, "modulation": MOD, "pixel_um": PIXEL_UM,
                                 "seeds": list(SEEDS),
                                 "response": {k: {f"{f:g}": v for f, v in r.items()} for k, r in rendered.items()}}
        out_json().write_text(json.dumps(doc, indent=2) + "\n")
    print("wrote", out_json().relative_to(REPO))
    plot()


if __name__ == "__main__":
    main()
