"""Steps 11-12: fit a colour negative stock to Kodak's curves and granularity.

Fits tone and grain together (``fit_colour.fit_stock``, three stages, about an hour) and writes:
  data/<stock>/stock_fit.json              fitted parameters, priors, errors, checks, sources
  docs/images/<figure>                     curves, errors, granularity, midscale neutral
                                           (step12_colour_stock.png for 5219, colour_stock_5207.png)

Checks printed: Status M R/G/B density errors (target 0.05 D, toe to shoulder),
granularity against Kodak's curves (target ~10%), the midscale neutral spectrum, D-min.

Usage: python scripts/fit_stock_colour.py [--film 5219|5207] [--from-json]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from filmsim import colour, densitometry, fit_colour, stocks  # noqa: E402

TARGET = 0.05  # PLAN.md Step 11 provisional target
GRAIN_TARGET = 0.10  # PLAN.md Step 12: granularity within ~10%
COLOURS = {"B": "#257de0", "G": "#00b894", "R": "#f47230"}  # validated default slots 1-3
TEXT, TEXT2, GRID, DATA = "#191919", "#666666", "#e6e6e6", "#b8b8b8"
FIGURES = {"5219": "step12_colour_stock.png", "5207": "colour_stock_5207.png"}
# the whole characteristic-curve graph of each stock
LOG_E_RANGE = {"5219": (-4.0, 1.0), "5207": (-3.7, 1.1)}


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)


def figure(res, curves, mid, grain, out_png):
    stock = res.stock
    st = stocks.get(stock.film)
    f = stock.film
    exp_label = f"log₁₀ exposure (lux-s, {st.reference_cct:.0f} K)"
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9.0))
    axs = axs.ravel()
    lo, hi = res.config.log_exposure_range
    le = np.linspace(max(lo, -4.0), min(hi, 1.1), 251)
    model = colour.neutral_status_m(le, stock, 64)

    ax = axs[0]
    for j, ch in enumerate(colour.LAYERS):
        x, d = curves[ch]
        ax.plot(x, d, color=COLOURS[ch], lw=6, alpha=0.25, solid_capstyle="round")
        ax.plot(le, model[:, j], color=COLOURS[ch], lw=2)
        ax.annotate(f"{ch} (Status M)", (le[-1], model[-1, j]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.plot([], [], color=TEXT2, lw=6, alpha=0.3, label=f"datasheet ({st.publication.split(' (')[0].replace('KODAK Publication ', '')})")
    ax.plot([], [], color=TEXT2, lw=2, label="model")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_xlim(le[0] - 0.1, le[-1] + 0.75)
    ax.set_xlabel(exp_label, color=TEXT2)
    ax.set_ylabel("density", color=TEXT2)
    style(ax, "A  Characteristic curves, three layers fitted jointly")

    ax = axs[1]
    ax.axhspan(-TARGET, TARGET, color="#f2f2f2", zorder=0)
    ax.text(le[0] + 0.05, TARGET - 0.004, f"target ±{TARGET:g}", fontsize=8.5, color=TEXT2, va="top")
    pred = fit_colour.predict(stock, curves, 64)
    for ch in colour.LAYERS:
        x, d = curves[ch]
        ax.plot(x, pred[ch] - d, color=COLOURS[ch], lw=1.6,
                label=f"{ch}: worst {res.max_abs_error[ch]:.3f}")
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_ylim(-0.07, 0.06)
    ax.legend(loc="lower right", frameon=False, fontsize=9, ncol=3, handlelength=1.2, columnspacing=1.0)
    ax.set_xlabel(exp_label, color=TEXT2)
    ax.set_ylabel("model − datasheet (density)", color=TEXT2)
    style(ax, "B  Fit error")

    ax = axs[2]
    le_k, kodak = grain
    lf = np.linspace(le_k[0], le_k[-1], 97)
    gm = fit_colour.predict_grain(stock, lf, res.config, 48, 4001)
    for j, ch in enumerate(colour.LAYERS):
        ax.plot(le_k, 1000 * kodak[ch], color=COLOURS[ch], lw=6, alpha=0.25, solid_capstyle="round")
        ax.plot(lf, 1000 * gm[:, j], color=COLOURS[ch], lw=2,
                label=f"{ch}: RMS {100 * res.grain_rms_rel_error[ch]:.0f}%, worst {100 * res.grain_max_rel_error[ch]:.0f}%")
    ax.set_yscale("log")
    ax.set_yticks([5, 7, 10, 15, 20, 30], ["5", "7", "10", "15", "20", "30"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set_xlabel(exp_label, color=TEXT2)
    ax.set_ylabel("diffuse RMS granularity (1000 σ_D, 48 µm)", color=TEXT2)
    style(ax, "C  Granularity: datasheet (wide, pale) and model")

    ax = axs[3]
    wl = colour.WL
    amounts = np.array(mid["dye_amounts"])
    ax.plot(wl, colour.dye_curve("midscale_neutral", wl, f), color=DATA, lw=6, solid_capstyle="round")
    ax.plot(wl, colour.spectral_density(amounts, wl, f), color=TEXT, lw=2)
    ax.plot([], [], color=DATA, lw=6, label="datasheet midscale neutral")
    ax.plot([], [], color=TEXT, lw=2, label=f"model at log E {mid['log_exposure']:.2f} =")
    ax.plot(wl, colour.dmin_spectrum(wl, f), color=TEXT2, lw=1.3, ls="--", label="   D-min (base + mask + fog)")
    for j, (ch, dye) in enumerate(zip(colour.LAYERS, colour.DYES)):
        ax.plot(wl, amounts[j] * colour.dye_curve(dye, wl, f), color=COLOURS[ch], lw=1.4,
                label=f"   + {amounts[j]:.2f} × {dye} dye ({ch} layer)")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set_xlim(400, 800)
    ax.set_ylim(-0.05, 2.25)
    ax.set_xlabel("wavelength (nm)", color=TEXT2)
    ax.set_ylabel("spectral density", color=TEXT2)
    style(ax, f"D  Midscale neutral: RMS error {mid['rms_error']:.3f}")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main():
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--film", default="5219", choices=sorted(stocks.NEGATIVES))
    ap.add_argument("--from-json", action="store_true", help="redo checks and figure from the stored fit")
    args = ap.parse_args()
    out_json = stocks.get(args.film).data_dir / "stock_fit.json"
    out_png = REPO / "docs" / "images" / FIGURES[args.film]
    cfg = fit_colour.ColourFitConfig(film=args.film, log_exposure_range=LOG_E_RANGE[args.film])
    if args.from_json:
        doc = json.loads(out_json.read_text())
        res = fit_colour.evaluate(np.array(list(doc["parameter_vector"].values())), cfg,
                                  grain=fit_colour.load_grain(cfg))
    else:
        res = fit_colour.fit_stock(cfg, verbose=1)
    curves = fit_colour.load_curves(cfg)
    grain = fit_colour.load_grain(cfg)
    stock = res.stock
    mid = colour.midscale_check(stock)
    dmin_curves = {ch: float(curves[ch][1][0]) for ch in colour.LAYERS}
    dmin_model = dict(zip(colour.LAYERS, map(float, colour.neutral_status_m(float(curves["B"][0][0]), stock, 64))))
    dmin_spectrum = dict(zip(colour.LAYERS, map(float, densitometry.status_m(
        colour.dmin_spectrum(colour.WL, args.film), colour.WL))))
    checks = {
        "target_max_abs_density_error": TARGET,
        "midscale_neutral": mid,
        "d_min": {"curves": dmin_curves, "model_at_first_point": dmin_model,
                  "status_m_of_dmin_spectrum": dmin_spectrum},
        "target_granularity_rel_error": GRAIN_TARGET,
        "granularity_log_exposure_offset": fit_colour.grain_offset(cfg),
        "fog_dye_amounts": {ch: s.developments[0].base_fog_density for ch, s in zip(colour.LAYERS, stock.layers)},
        "fog_grain_dye_amounts": dict(zip(colour.LAYERS, map(float, stock.fog_grain_amounts()))),
        "max_dye_amounts": dict(zip(colour.LAYERS, map(float, stock.max_dye_amounts()))),
    }
    fit_colour.to_json(res, out_json, checks)
    figure(res, curves, mid, grain, out_png)

    print(f"fit: {res.nfev} evaluations")
    print("1. Status M curves, max |model - datasheet| (target 0.05):")
    for ch in colour.LAYERS:
        print(f"   {ch}: max {res.max_abs_error[ch]:.4f}, rms {res.rms_error[ch]:.4f}")
    print(f"   granularity vs Kodak (target ~10%), log E = log rel. E {checks['granularity_log_exposure_offset']:+.3f}:")
    for ch in colour.LAYERS:
        print(f"   {ch}: rms {100 * res.grain_rms_rel_error[ch]:.1f}%, worst {100 * res.grain_max_rel_error[ch]:.1f}%")
    print(f"2. midscale neutral: log E {mid['log_exposure']:.3f}; dye amounts "
          f"{np.round(mid['dye_amounts'], 3)} (best fit to the curve {np.round(mid['best_dye_amounts'], 3)})")
    print(f"   spectral error {mid['band_nm'][0]:.0f}-{mid['band_nm'][1]:.0f} nm: rms {mid['rms_error']:.4f}, "
          f"max {mid['max_abs_error']:.4f} (best possible with these dyes: rms {mid['rms_floor']:.4f})")
    print("3. D-min: curves", {k: round(v, 3) for k, v in dmin_curves.items()},
          "model", {k: round(v, 3) for k, v in dmin_model.items()},
          "D-min spectrum alone", {k: round(v, 3) for k, v in dmin_spectrum.items()})
    print("   fog grain dye", {k: round(v, 3) for k, v in checks["fog_grain_dye_amounts"].items()},
          " extra fog density", {k: round(v, 4) for k, v in checks["fog_dye_amounts"].items()},
          " ceilings", {k: round(v, 3) for k, v in checks["max_dye_amounts"].items()})
    print("wrote", out_json.relative_to(REPO), "and", out_png.relative_to(REPO))


if __name__ == "__main__":
    main()
