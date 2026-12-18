"""Step 4: virtual step wedge, comparing the reference renderer with the analytic model.

For each development time, renders 21 uniform patches (log H = -3.0 ... 0.0 in 0.15
steps, like a 21-step sensitometric tablet) with an independent seed per patch. It
measures each patch's macro density with a block standard error and compares it with
filmsim.model.density.

It also re-scores the same renders against deliberately wrong models, to show the
comparison is sensitive enough to catch real mistakes.

Writes docs/images/step_wedge_5222.png and out/step4/step_wedge.csv.
With --renderer mlx it renders on the GPU (lattice sampling, 256 x 256 px patches) and
writes to out/step5/ instead.
Usage: python scripts/step_wedge_5222.py [--renderer ref|mlx]
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr
from scipy.stats import chi2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from filmsim import fit, measure, model, render_ref  # noqa: E402

TIMES = (4.0, 5.0, 6.5, 9.0, 12.0)
STEPS = np.round(np.arange(-3.0, 0.0 + 1e-9, 0.15), 2)
PIXEL_UM, SHAPE, N_SAMPLES = 6.0, (128, 128), 8
COLORS = {4.0: "#4C78A8", 5.0: "#72B7B2", 6.5: "#54A24B", 9.0: "#F58518", 12.0: "#E45756"}


def wedge_seed(t: float, i: int) -> int:
    return 40_000 + int(round(t * 10)) * 100 + i


def deterministic_absorption_density(log_h, stock, t):
    """Model variant with N = lam exactly (no Poisson noise in photon absorption)."""
    dev = stock.development(t)
    H = 10.0 ** np.asarray(log_h, float)
    total = 0.0
    for pop, k_med in zip(stock.populations, dev.threshold_median):
        r, w = model._lognormal_nodes(pop.radius_median, pop.radius_sigma, 64)
        lam = pop.quantum_efficiency * stock.photons_per_um2_per_lux_s * np.pi * r[None, :] ** 2 * H[:, None]
        pdev = ndtr((np.log(lam) - np.log(k_med)) / pop.threshold_sigma)
        total = total + pop.density * np.sum(pdev * np.pi * (dev.developed_radius_ratio * r) ** 2 * w, -1)
    return dev.base_fog_density + total / model.LN10


def scale_thresholds(stock, factor):
    devs = tuple(dataclasses.replace(d, threshold_median=tuple(k * factor for k in d.threshold_median))
                 for d in stock.developments)
    return dataclasses.replace(stock, developments=devs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renderer", choices=["ref", "mlx"], default="ref")
    args = ap.parse_args()
    if args.renderer == "mlx":
        from filmsim import render_mlx

        def do_render(lh, t, seed):
            return render_mlx.render(10**lh, stock, t, PIXEL_UM, shape=(256, 256), seed=seed)
        out_dir, plot_path = REPO / "out/step5", REPO / "out/step5/step_wedge_mlx.png"
    else:
        def do_render(lh, t, seed):
            return render_ref.render(10**lh, stock, t, PIXEL_UM, shape=SHAPE, seed=seed, n_samples=N_SAMPLES)
        out_dir, plot_path = REPO / "out/step4", REPO / "docs/images/step_wedge_5222.png"

    stock = fit.from_json(REPO / "data/double_x_5222/tone_fit.json")
    rows = []
    t0 = time.time()
    for t in TIMES:
        for i, lh in enumerate(STEPS):
            r = do_render(lh, t, wedge_seed(t, i))
            m = measure.patch_density(r.transmittance)
            rows.append((t, lh, m.density, m.stderr))
        print(f"{t:g} min rendered ({time.time() - t0:.0f} s)")
    rows = np.array(rows)

    def score(predict):
        out = {}
        for t in TIMES:
            sel = rows[:, 0] == t
            z = (rows[sel, 2] - predict(rows[sel, 1], t)) / rows[sel, 3]
            out[t] = z
        allz = np.concatenate(list(out.values()))
        return out, float(np.sum(allz**2)), allz.size

    z_true, c2, dof = score(lambda lh, t: model.density(lh, stock, t, 64))
    print("\nrenderer vs analytic model (z = (rendered - model) / stderr)")
    for t in TIMES:
        z = z_true[t]
        print(f"  {t:4g} min: max|z| {np.max(np.abs(z)):.2f}  chi2 {np.sum(z**2):6.1f} / {z.size}  "
              f"p = {chi2.sf(np.sum(z**2), z.size):.3f}")
    print(f"  all     : chi2 {c2:.1f} / {dof}  p = {chi2.sf(c2, dof):.3f}")
    sel = rows[:, 3]
    print(f"  median stderr {np.median(sel):.4f} D (range {sel.min():.4f}-{sel.max():.4f})")

    print("\nsame renders vs deliberately wrong models (should be rejected)")
    wrong = {
        "thresholds x 1.03": lambda lh, t: model.density(lh, scale_thresholds(stock, 1.03), t, 64),
        "thresholds x 0.97": lambda lh, t: model.density(lh, scale_thresholds(stock, 0.97), t, 64),
        "no Poisson photon noise": lambda lh, t: deterministic_absorption_density(lh, stock, t),
        "base + fog + 0.005": lambda lh, t: model.density(lh, stock, t, 64) + 0.005,
    }
    for name, f in wrong.items():
        _, c2w, _ = score(f)
        print(f"  {name:24s} chi2 {c2w:8.1f} / {dof}  p = {chi2.sf(c2w, dof):.2g}")

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "step_wedge.csv", "w", newline="") as f:
        wtr = csv.writer(f)
        wtr.writerow(["dev_time_min", "log_exposure_lux_s", "rendered_density", "stderr", "model_density", "z"])
        for (t, lh, d, se) in rows:
            md = float(model.density(np.array([lh]), stock, t, 64)[0])
            wtr.writerow([t, lh, f"{d:.5f}", f"{se:.5f}", f"{md:.5f}", f"{(d - md) / se:.3f}"])

    # ---- plot
    fig, (ax, axz) = plt.subplots(2, 1, figsize=(8, 8), dpi=150, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.3]})
    xf = np.linspace(-3.1, 0.1, 300)
    for k, t in enumerate(TIMES):
        sel = rows[:, 0] == t
        c = COLORS[t]
        ax.plot(xf, model.density(xf, stock, t, 64), color=c, lw=1.3, label=f"{t:g} min")
        ax.plot(rows[sel, 1], rows[sel, 2], "o", ms=3.5, mfc="white", mec=c, mew=1.0)
        axz.plot(rows[sel, 1] + (k - 2) * 0.018, z_true[t], "o", ms=3.5, color=c)
    ax.set_ylabel("Density")
    who = "MLX renderer" if args.renderer == "mlx" else "reference renderer"
    ax.set_title(f"Step wedge: {who} (circles) vs. analytic model (lines)", fontsize=10)
    ax.legend(title="D-96 development", fontsize=8, title_fontsize=8, frameon=False, loc="upper left")
    ax.grid(alpha=0.25, lw=0.5)
    axz.axhspan(-2, 2, color="0.92", lw=0)
    axz.axhline(0, color="0.5", lw=0.6)
    axz.set_ylim(-4.5, 4.5)
    axz.set_ylabel("(rendered − model) / std. error")
    axz.set_xlabel("log₁₀ exposure (lux-seconds)")
    axz.text(0.01, 0.04, f"χ² = {c2:.0f} for {dof} patches (p = {chi2.sf(c2, dof):.2f});  "
             f"typical std. error {np.median(rows[:, 3]):.4f} D", transform=axz.transAxes, fontsize=7.5, color="0.3")
    axz.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(plot_path)
    print(f"\nwrote {plot_path.relative_to(REPO)} and {(out_dir / 'step_wedge.csv').relative_to(REPO)}")


if __name__ == "__main__":
    main()
