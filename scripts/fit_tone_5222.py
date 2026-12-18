"""Step 2: fit the analytic tone model to all five Double-X 5222 characteristic curves.

Writes:
  data/double_x_5222/tone_fit.json     fitted parameters, fixed priors, errors, source
  docs/images/tone_fit_5222.png        fitted curves over the digitized datasheet curves

Usage: python scripts/fit_tone_5222.py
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
from filmsim import fit, model  # noqa: E402

TARGET = 0.05  # provisional density error target (PLAN.md Step 2)
COLORS = {4.0: "#4C78A8", 5.0: "#72B7B2", 6.5: "#54A24B", 9.0: "#F58518", 12.0: "#E45756"}


def max_slope(x, y, window=1.0):
    step = np.median(np.diff(x))
    w = int(round(window / step))
    return max(np.polyfit(x[i:i + w + 1], y[i:i + w + 1], 1)[0] for i in range(len(x) - w))


def main():
    cfg = fit.FitConfig()
    res = fit.fit(cfg)
    curves = fit.load_curves(cfg)
    stock = res.stock

    print(f"fit: {len(res.x)} free parameters, {res.nfev} evaluations")
    gam = {}
    print("time  max|err|  rms     gamma: printed  datasheet  model")
    for t, (le, d) in curves.items():
        xf = np.arange(le[0], le[-1] + 1e-9, 0.02)
        gam[t] = (float(max_slope(le, d)), float(max_slope(xf, model.density(xf, stock, t, 64))))
        label = {4.0: 0.50, 5.0: 0.56, 6.5: 0.66, 9.0: 0.84, 12.0: 1.05}[t]
        print(f"{t:4g}  {res.max_abs_error[t]:.4f}   {res.rms_error[t]:.4f}  {label:.2f}    {gam[t][0]:.3f}      {gam[t][1]:.3f}")

    notes = {
        "fixed_priors": {
            "radius_median_um": "Step 2 placeholders 0.50 / 0.25 scaled by 0.6819 to match Kodak's RMS "
                                "granularity 14 (scripts/calibrate_granularity_5222.py)",
            "radius_sigma": "0.30 for both populations (prior)",
            "quantum_efficiency": "0.3 for both populations; trades off against threshold_median (see fit.py)",
            "developed_radius_ratio at 6.5 min": "1.3; only density * ratio^2 is identifiable from mean density",
            "base_fog_density": "shared base + net fog(t) from the datasheet time-fog inset (axis units x 0.01)",
        },
        "gamma_max_slope_1logE": {f"{t:g}": {"datasheet_digitized": a, "model": b} for t, (a, b) in gam.items()},
        "max_density_all_developed": {f"{t:g}": model.max_density(stock, t) for t in cfg.times},
        "rms_granularity_1000sigmaD_netD1_48um": {f"{t:g}": 1000 * model.rms_granularity(stock, t)
                                                  for t in cfg.times},
        "generated_by": "scripts/fit_tone_5222.py",
    }
    fit.to_json(res, REPO / "data/double_x_5222/tone_fit.json", notes)

    # ---- plot
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(8, 8.5), dpi=150, sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.3]})
    xf = np.linspace(-3.4, 0.4, 400)
    for t, (le, d) in curves.items():
        c = COLORS[t]
        ax.plot(le[::4], d[::4], "o", ms=3.2, mfc="none", mec=c, mew=0.9)
        ax.plot(xf, model.density(xf, stock, t, 64), "-", color=c, lw=1.6, label=f"{t:g} min")
        axr.plot(le, model.density(le, stock, t, 64) - d, "-", color=c, lw=1.2)
    ax.axvspan(-3.4, -3.0, color="0.93", lw=0)
    ax.axvspan(curves[6.5][0][-1], 0.4, color="0.93", lw=0)
    ax.text(-3.2, 0.06, "beyond\ndatasheet", fontsize=7.5, color="0.45", ha="center")
    ax.text(0.0, 0.06, "beyond datasheet\n(extrapolated)", fontsize=7.5, color="0.45", ha="center")
    ax.set_ylabel("Density (Status M blue, incl. base + fog)")
    ax.set_title("Double-X 5222 in D-96 at 21 °C: analytic grain model vs. Kodak datasheet", fontsize=10)
    ax.legend(title="Development", fontsize=8, title_fontsize=8, frameon=False, loc="upper left",
              bbox_to_anchor=(0.0, 0.88))
    ax.text(0.02, 0.98, "circles: digitized Kodak curve (H-1-5222, p.3)   lines: fitted model",
            transform=ax.transAxes, fontsize=7.5, va="top", color="0.3")
    ax.set_ylim(0, 2.8)
    ax.grid(alpha=0.25, lw=0.5)
    axr.axhspan(-TARGET, TARGET, color="0.92", lw=0)
    axr.axhline(0, color="0.5", lw=0.6)
    axr.text(-3.37, TARGET * 0.75, f"±{TARGET} target", fontsize=7.5, color="0.45", va="top")
    axr.set_ylim(-0.06, 0.06)
    axr.set_ylabel("Model − datasheet (D)")
    axr.set_xlabel("log₁₀ exposure (lux-seconds)")
    axr.set_xlim(-3.4, 0.4)
    axr.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    out = REPO / "docs/images/tone_fit_5222.png"
    fig.savefig(out)
    print("wrote", out.relative_to(REPO), "and data/double_x_5222/tone_fit.json")
    worst = max(res.max_abs_error.values())
    print(f"worst error {worst:.4f} D -> {'PASS' if worst <= TARGET else 'FAIL'} (target {TARGET})")


if __name__ == "__main__":
    main()
