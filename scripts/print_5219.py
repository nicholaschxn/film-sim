"""Step 14 checkpoint: VISION3 500T 5219 printed on VISION 2383.

Checks (printed, and drawn to docs/images/step14_print.png):

1. LAD: an 18% grey metered at EI 500 under 3200 K prints neutral at visual density 1.0;
2. grey scale: greys from −6 to +6 stops print neutral (CIELAB C* against the print's
   D-min under xenon), for the one-light 3200 K print, a 5500 K scene timed to grey, and
   the same with the interlayer preset;
3. the 2383 data the print rests on: the Status A curves the tone model inverts exactly,
   and the D-min spectrum found inside Kodak's visual neutral.

    python scripts/print_5219.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from filmsim import colour, pipeline_colour as pc, print_2383 as p23  # noqa: E402

OUT = ROOT / "docs" / "images" / "step14_print.png"
STOPS = np.arange(-6.0, 6.01, 0.25)
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SERIES = {  # categorical slots in fixed order
    "3200 K, LAD lights": "#2a6fdb",
    "5500 K, timed to grey": "#e8803a",
    "5500 K, timed, interlayer preset": "#3aa66b",
}
LAYER_COLOURS = ("#2a6fdb", "#3aa66b", "#d64545")  # B, G, R


def grey_scale(process, cct_k, timed):
    printer = pc.printer_for(process, cct_k=cct_k if timed else 3200.0)
    neg = pc.grey_dye_amounts(process, cct_k=cct_k, stops=STOPS)
    cp = printer.print_dye_amounts(neg)
    xyz = p23.print_xyz(cp)
    lab = p23.lab(xyz, p23.print_white_xyz())
    return dict(printer=printer, vd=-np.log10(xyz[..., 1]), L=lab[..., 0], a=lab[..., 1], b=lab[..., 2],
                C=np.hypot(lab[..., 1], lab[..., 2]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    base = pc.make_process()
    il = pc.make_process(interlayer="kodak")
    runs = {
        "3200 K, LAD lights": grey_scale(base, 3200.0, False),
        "5500 K, timed to grey": grey_scale(base, 5500.0, True),
        "5500 K, timed, interlayer preset": grey_scale(il, 5500.0, True),
    }

    # 1. LAD
    lad = pc.grey_dye_amounts(base)
    printer = runs["3200 K, LAD lights"]["printer"]
    c = printer.print_dye_amounts(lad)
    xyz = p23.print_xyz(c)
    lab = p23.lab(xyz, p23.print_white_xyz())
    print("LAD negative: dye amounts", np.round(lad, 3), " Status M", np.round(colour.status_m_from_amounts(lad), 3))
    print(f"printer lights (log E): {np.round(printer.lights_log_e, 3)}")
    print(f"LAD print: visual density {-np.log10(xyz[1]):.4f}, a* {lab[1]:+.3f}, b* {lab[2]:+.3f}, "
          f"Status A {np.round(p23.status_a_of_dyes(c), 3)}")

    # 2. grey scale
    print("\ngrey scale (stops from the meter → print visual density, L*, C*):")
    print("stops " + "".join(f"| {k:<34}" for k in runs))
    for s in (-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6):
        i = int(np.argmin(abs(STOPS - s)))
        print(f"{s:+5d} " + "".join(f"| D {r['vd'][i]:5.2f}  L* {r['L'][i]:5.1f}  C* {r['C'][i]:4.2f}      "
                                    for r in runs.values()))
    for k, r in runs.items():
        pts = pc.points_from_lad(r["printer"], base)
        print(f"{k}: worst C* {r['C'].max():.2f} at {STOPS[np.argmax(r['C'])]:+.2f} stops; "
              f"lights {pts[0]:+.1f} / {pts[1]:+.1f} / {pts[2]:+.1f} points from the LAD lights")

    # figure
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.2))
    a = ax[0, 0]
    for k, r in runs.items():
        a.plot(STOPS, r["vd"], color=SERIES[k], lw=2, label=k)
    a.plot([0], [1.0], "o", ms=8, mfc="white", mec=INK, mew=1.5, zorder=5)
    a.annotate("LAD: visual density 1.00", (0, 1.0), (0.6, 1.55), color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
    a.set(xlabel="scene grey, stops from the meter reading (EI 500)", ylabel="print visual density (xenon)",
          title="(a) Grey scale through negative and print")
    a.legend(frameon=False, loc="upper right")
    a.grid(color=GRID, lw=0.6)

    a = ax[0, 1]
    for k, r in runs.items():
        a.plot(STOPS, r["C"], color=SERIES[k], lw=2, label=k)
    a.axhline(2.0, color=MUTED, lw=0.8, ls="--")
    a.text(-5.9, 2.15, "C* 2 (roughly just noticeable)", color=MUTED, fontsize=8)
    a.set(xlabel="scene grey, stops from the meter reading", ylabel="chroma C* against the print's D-min",
          title="(b) Neutrality of the grey scale", ylim=(0, max(7.0, max(r['C'].max() for r in runs.values()) * 1.1)))
    a.grid(color=GRID, lw=0.6)

    a = ax[1, 0]
    cur = p23._curves()
    x, cdy = p23.tone_table()
    sa = p23.status_a_of_dyes(cdy)
    for k, name in enumerate(("B", "G", "R")):
        lx, d = cur[colour.LAYERS[k]]
        a.plot(lx, d, "o", ms=2.5, color=LAYER_COLOURS[k], alpha=0.6, label=f"{name}: Kodak (digitized)")
        a.plot(x, sa[:, k], color=LAYER_COLOURS[k], lw=1.2, label=f"{name}: model")
    a.set(xlabel="log exposure (lux-s, 2383 sensitometer)", ylabel="Status A density",
          title="(c) 2383 curves: exact inversion into dye amounts")
    a.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
    a.grid(color=GRID, lw=0.6)

    a = ax[1, 1]
    wl = p23.WL
    vn = p23.dye_curve("visual_neutral", wl)
    dyes = p23.dye_spectra(wl)
    dmin = p23.dmin_spectrum(wl)
    a.plot(wl, vn, color=INK, lw=2, label="Kodak visual neutral (D 1.0)")
    a.plot(wl, dyes.sum(0), color=MUTED, lw=1.5, ls="--", label="sum of Kodak's three dyes")
    a.plot(wl, dmin, color="#8a5cc2", lw=2, label="difference, smoothed = D-min")
    for k in range(3):
        a.plot(wl, dyes[k], color=LAYER_COLOURS[k], lw=0.8, alpha=0.7)
    a.set(xlabel="wavelength (nm)", ylabel="diffuse spectral density",
          title="(d) 2383 D-min inside Kodak's visual neutral", ylim=(0, 1.5))
    a.legend(frameon=False, fontsize=8, loc="upper right")
    a.grid(color=GRID, lw=0.6)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
