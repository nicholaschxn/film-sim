"""Step 10 checkpoint: spectral upsampling and three-layer exposure of VISION3 5219.

Checks, printed:
1. upsampled spectra reproduce their XYZ (direct fits and table lookups, 3200 K and
   5500 K illuminants, colours across the illuminant-adapted sRGB gamut);
2. a neutral under 3200 K exposes the layers in the datasheet's balance: the spectral
   sensitivity curves (absolute, 1 / erg·cm⁻² to reach D-min + 0.2) integrated over
   3200 K light, against where the 3200 K characteristic curves reach D-min + 0.2;
3. Kodak's EI 500 (3200 K) against EI 320 (5500 K + WRATTEN 2 No. 85), within 1/3 stop.

Also writes docs/images/step10_spectral_exposure.png.

Usage:
    python scripts/spectral_exposure_5219.py [--no-figure]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from filmsim import layers, spectral, units, upsample  # noqa: E402

SRGB_XY = np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]])
COLOURS = {"B": "#257de0", "G": "#00b894", "R": "#f47230"}  # validated default slots 1-3
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def xyz_check(cct, n=20000, seed=0):
    up = upsample.for_blackbody(cct)
    w = upsample._colour_weights(up.illuminant, up.wavelengths)
    m = upsample.rgb_to_xyz_matrix(SRGB_XY)
    m = m * np.linalg.solve(m, w.sum(axis=0))  # sRGB with white = the illuminant
    rng = np.random.default_rng(seed)
    rgb = rng.uniform(0, 1, (n, 3))
    xyz = rgb * rng.uniform(0.01, 20, (n, 1)) @ m.T
    tab = up.tabulate(spectral.cmf_xyz(up.wavelengths))
    rel_table = np.abs(up.lookup(tab, xyz @ up.rgb_from_xyz.T) - xyz).max(axis=1) / xyz[:, 1]
    norm = rgb[:3000] / (2 * rgb[:3000].max(axis=1, keepdims=True))
    c, de = upsample.fit_coefficients(norm @ m.T, up.illuminant)
    x2 = upsample.reflectance(c) @ w
    rel_fit = np.abs(x2 - norm @ m.T).max(axis=1) / (norm @ m.T)[:, 1]
    return dict(table_max=float(rel_table.max()), fit_max=float(rel_fit.max()), fit_de=float(de.max()),
                nodes_bad=float((up.residual_de > 0.01).mean()), node_de_max=float(up.residual_de.max()))


def lights():
    wl = layers.WL
    return {"3200 K": (units.blackbody(wl, 3200), None),
            "5500 K + No. 85": (units.blackbody(wl, 5500), "85"),
            "5500 K, no filter": (units.blackbody(wl, 5500), None)}


def figure(path, balance, speeds):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8), dpi=150, gridspec_kw=dict(width_ratios=[1.35, 0.9, 1.2]))

    # A: spectral sensitivities
    ax = axs[0]
    wl = np.arange(360, 700.5, 1.0)
    s = layers.layer_sensitivity(wl)
    names = {"B": "blue-sensitive\n(yellow dye)", "G": "green-sensitive\n(magenta dye)", "R": "red-sensitive\n(cyan dye)"}
    for k, row in zip(layers.LAYERS, s):
        ok = row > 0
        ax.plot(wl[ok], np.log10(row[ok]), color=COLOURS[k], lw=2)
        i = np.argmax(row)
        ax.annotate(names[k], (wl[i], np.log10(row[i])), xytext=(0, 6), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set(xlabel="wavelength (nm)", ylabel="log sensitivity (1 / erg·cm⁻²)", xlim=(360, 700), ylim=(0.4, 3.8))
    ax.set_title("A  Layer sensitivities (H-1-5219)", loc="left", fontsize=10, color=TEXT)

    # B: balance under 3200 K, predicted from spectra vs read from the curves
    ax = axs[1]
    ys = np.arange(3)[::-1]
    for y, k in zip(ys, layers.LAYERS):
        p, r = balance[k]
        ax.plot([r, p], [y, y], color=GRID, lw=2, zorder=1)
        ax.scatter([r], [y], s=60, color="white", edgecolor=COLOURS[k], lw=2, zorder=2)
        ax.scatter([p], [y], s=60, color=COLOURS[k], edgecolor="white", lw=2, zorder=3)
        ax.annotate(f"{p - r:+.2f}", ((p + r) / 2, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=8, color=TEXT)
    ax.set_yticks(ys, [f"{k} layer" for k in layers.LAYERS])
    ax.set(xlabel="log₁₀ lux-s at D-min + 0.2 (3200 K)", ylim=(-0.6, 2.6))
    ax.scatter([], [], s=40, color="white", edgecolor=TEXT2, lw=2, label="characteristic curve")
    ax.scatter([], [], s=40, color=TEXT2, label="spectral sensitivity")
    ax.legend(loc="lower left", fontsize=7.5, frameon=False)
    ax.set_title("B  Two graphs, one balance", loc="left", fontsize=10, color=TEXT)

    # C: exposure per metered lux, relative to 3200 K, in stops
    ax = axs[2]
    labels = list(speeds)
    x = np.arange(len(labels))
    bw = 0.25
    for j, k in enumerate(layers.LAYERS):
        v = [np.log2(speeds[lab][0][j]) for lab in labels]
        ax.bar(x + (j - 1) * bw, v, width=bw - 0.03, color=COLOURS[k], label=f"{k} layer", zorder=2)
    ax.axhline(0, color=TEXT2, lw=0.8, zorder=3)
    for i, lab in enumerate(labels):
        ei = speeds[lab][1]
        ax.annotate(f"EI {ei:.0f}", (x[i], 1.55), ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, labels)
    ax.set(ylabel="layer exposure vs. 3200 K (stops)", ylim=(-1.0, 1.75))
    ax.legend(loc="lower right", fontsize=7.5, frameon=False, ncol=3)
    ax.set_title("C  Same metered light, other illuminants", loc="left", fontsize=10, color=TEXT)
    for a in axs:
        a.grid(axis="y" if a is not axs[1] else "x", color=GRID, lw=0.6, zorder=0)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    print("1. upsampled spectra vs. their XYZ (relative error, worst case)")
    for cct in (3200.0, 5500.0):
        r = xyz_check(cct)
        print(f"   {cct:.0f} K: table lookup {r['table_max']:.1e}, direct fit {r['fit_max']:.1e} (ΔE {r['fit_de']:.1e});"
              f" Rec.2020 nodes not fitted (ΔE > 0.01): {100 * r['nodes_bad']:.2f}% (worst ΔE {r['node_de_max']:.1f})")

    print("2. neutral under 3200 K: log10 lux-s at D-min + 0.2")
    balance = layers.balance_at_3200k()
    for k, (p, r) in balance.items():
        print(f"   {k}: from spectral sensitivity {p:.3f}, from characteristic curve {r:.3f}, difference {p - r:+.3f}")

    print("3. exposure index")
    speeds = {}
    for lab, (spd, f) in lights().items():
        rs = layers.relative_speed(spd, filter_name=f)
        ei = layers.predicted_ei(spd, filter_name=f)
        speeds[lab] = (rs, ei)
        print(f"   {lab:18s} layer exposure vs 3200 K (stops) B {np.log2(rs[0]):+.2f}  G {np.log2(rs[1]):+.2f}"
              f"  R {np.log2(rs[2]):+.2f}   predicted EI {ei:.0f}")
    ei85 = speeds["5500 K + No. 85"][1]
    err = np.log2(ei85 / layers.EI_DAYLIGHT_85)
    print(f"   Kodak: EI {layers.EI_TUNGSTEN:.0f} at 3200 K, {layers.EI_DAYLIGHT_85:.0f} at 5500 K + No. 85;"
          f" predicted {ei85:.0f} ({err:+.2f} stop) -> {'PASS' if abs(err) <= 1 / 3 else 'FAIL'} (within 1/3 stop)")
    if not args.no_figure:
        out = REPO / "docs/images/step10_spectral_exposure.png"
        figure(out, balance, speeds)
        print("wrote", out.relative_to(REPO))


if __name__ == "__main__":
    main()
