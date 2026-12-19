"""Step 13: halation and interlayer effects on VISION3 500T 5219 (unfitted priors).

Checks printed:
1. With the defaults (rem-jet halation, no interlayer inhibition) the neutral Status M
   curves still match the datasheet within the 0.05 target, and how far the other
   settings move them (rem-jet removed: the film gains red speed; interlayer: none, by
   construction).
2. The Kodak-gap interlayer preset reproduces the Step 10 narrow-band speed gaps.
3. A synthetic scene (point lights, a bright window, colour patches, a grey wedge) is
   developed three ways and written to docs/images/step13_effects.png, with the halo's
   radial profile and the patches' density changes. Mean dye amounts, no grain; shown
   through a simple per-channel inversion of the negative (not the 2383 print: Step 14).

Usage: python scripts/effects_5219.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from filmsim import colour, develop_colour as dc, fit_colour, halation as hal, interlayer as il, pipeline  # noqa: E402

TARGET = 0.05
PIXEL_UM = 5.0
SHAPE = (720, 1040)  # 3.6 × 5.2 mm
HM = pipeline.metered_exposure(500.0)  # metered grey at EI 500 (Step 10 anchor)
COLOURS = {"B": "#257de0", "G": "#00b894", "R": "#f47230"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
OUT_PNG = REPO / "docs" / "images" / "step13_effects.png"
PATCHES = {  # stops relative to grey, per layer (B, G, R)
    "red": (-2.0, -2.0, 1.0), "green": (-1.5, 0.5, -2.0), "blue": (1.0, -1.5, -2.0),
    "cyan": (0.0, 0.0, -2.5), "magenta": (0.5, -2.0, 0.5), "yellow": (-2.5, 0.5, 0.5)}
LIGHTS = [((0.9, 0.8), 6.0), ((2.0, 0.8), 8.0), ((3.1, 0.8), 10.0)]  # (x, y) mm, stops over grey
LIGHT_RADIUS_UM = 30.0


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8.5)


# --------------------------------------------------------------------------- checks


def curve_check(proc: dc.ColourProcess) -> dict:
    """Max |model − datasheet| of the neutral Status M curves after the effects (uniform fields)."""
    curves = fit_colour.load_curves(fit_colour.ColourFitConfig())
    gain = proc.halation.uniform_gain()
    out = {}
    for j, ch in enumerate(colour.LAYERS):
        x, d = curves[ch]
        H = np.broadcast_to((10.0 ** x)[:, None, None, None] * gain, (x.size, 1, 1, 3))
        E = np.concatenate([proc.interlayer.apply(np.broadcast_to(h, (4, 4, 3)), proc.stock, PIXEL_UM, "wrap")[:1, :1]
                            for h in H])[:, 0, :]
        sm = colour.status_m_from_amounts(proc.mean_dye_amounts(E))[:, j]
        out[ch] = float(np.max(np.abs(sm - d)))
    return out


# --------------------------------------------------------------------------- scene


def scene() -> np.ndarray:
    h, w = SHAPE
    y, x = (np.mgrid[0:h, 0:w] + 0.5) * PIXEL_UM * 1e-3  # mm
    stops = np.full((h, w, 3), -3.0)
    for (cx, cy), s in LIGHTS:
        stops[np.hypot(x - cx, y - cy) <= LIGHT_RADIUS_UM * 1e-3] = s
    stops[(np.abs(x - 4.3) <= 0.35) & (np.abs(y - 0.8) <= 0.25)] = 4.0  # a bright window
    for i, v in enumerate(PATCHES.values()):
        cx = 0.55 + i * 0.82
        stops[(np.abs(x - cx) <= 0.3) & (np.abs(y - 1.95) <= 0.3)] = v
    for i, s in enumerate(np.linspace(-4, 3, 8)):
        stops[(x >= 0.3 + i * 0.58) & (x < 0.3 + (i + 1) * 0.58) & (np.abs(y - 3.0) <= 0.25)] = s
    return HM * 2.0**stops


def positive(sm: np.ndarray, proc: dc.ColourProcess) -> np.ndarray:
    """Simple per-channel inversion for display: grey → 0.18, slope from each channel's curve."""
    le = np.log10(HM) + np.array([-0.3, 0.0, 0.3])
    ref = colour.neutral_status_m(le, proc.stock)
    gamma = (ref[2] - ref[0]) / 0.6
    lin = 0.18 * 10.0 ** ((sm - ref[1]) / gamma)  # denser negative → brighter positive
    lin = np.clip(lin / (1 + lin / 4.0) * 1.045, 0, 1)  # gentle shoulder so the lights don't clip hard
    lin = lin[..., ::-1]  # Status M B, G, R → display R, G, B
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def develop(proc, H):
    E = proc.effective_exposure(H, PIXEL_UM)
    return colour.status_m_from_amounts(proc.mean_dye_amounts(E))


def main():
    base = dc.load_5219()
    gap = il.kodak_gap_preset(base.stock)
    procs = {"defaults (rem-jet, no interlayer)": base,
             "rem-jet removed (CineStill-style)": base.with_(halation=hal.REMJET_REMOVED),
             "interlayer: Kodak-gap preset": base.with_(interlayer=gap)}

    print("1. neutral curves vs datasheet, max |error| (target 0.05):")
    for name, p in procs.items():
        e = curve_check(p)
        print(f"   {name}: " + ", ".join(f"{k} {v:.4f}" for k, v in e.items()))
    print(f"   halation reflected fraction, rem-jet {hal.REMJET.reflected_fraction()['total']:.4f}, "
          f"removed {hal.REMJET_REMOVED.reflected_fraction()['total']:.3f}; uniform red gain without rem-jet "
          f"{np.log10(hal.REMJET_REMOVED.uniform_gain()[2]):+.3f} log E; ring radius "
          f"{hal.REMJET_REMOVED.critical_radius_um:.0f} µm")
    n = gap.notes
    print("2. narrow-band gaps (log E, + = faster than white light), B/G/R:")
    print("   Kodak (B less 0.04 UV) " + " ".join(f"{g:+.3f}" for g in n["target_gaps"]))
    print("   no inhibition         " + " ".join(f"{g:+.3f}" for g in n["gaps_without_inhibition"]))
    print("   preset                " + " ".join(f"{il.narrow_band_gap(base.stock, gap, layer=k):+.3f}" for k in range(3))
          + "   m = " + " ".join(f"{m:.3f}" for m in n["m"]))

    H = scene()
    out = {name: develop(p, H) for name, p in procs.items()}
    fig = plt.figure(figsize=(14, 7.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.95], hspace=0.3, wspace=0.3)
    for i, (name, sm) in enumerate(out.items()):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(positive(sm, base), extent=(0, SHAPE[1] * PIXEL_UM / 1000, SHAPE[0] * PIXEL_UM / 1000, 0))
        ax.set_title(f"{'ABC'[i]}  {name}", loc="left", fontsize=10.5, color=TEXT)
        ax.set_xlabel("mm", fontsize=8.5, color=TEXT2)
        ax.tick_params(colors=TEXT2, labelsize=8)

    # D: zoom on the brightest light
    (cx, cy), _ = LIGHTS[-1]
    r0, c0 = int(cy * 1000 / PIXEL_UM), int(cx * 1000 / PIXEL_UM)
    half = 90
    names = list(out)
    crops = [positive(out[n], base)[r0 - half:r0 + half, c0 - half:c0 + half] for n in names[:2]]
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(np.concatenate([crops[0], np.ones((2 * half, 6, 3)), crops[1]], axis=1))
    ax.set_axis_off()
    ax.set_title("D  +10-stop light (0.9 mm): rem-jet | removed", loc="left", fontsize=10.5, color=TEXT)

    # E: halo profile (red and green density above the surround)
    ax = fig.add_subplot(gs[1, 1])
    yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    rr = np.hypot((yy + 0.5) * PIXEL_UM - cy * 1000, (xx + 0.5) * PIXEL_UM - cx * 1000)
    sel = (rr < 700) & (np.abs(yy * PIXEL_UM - cy * 1000) < 700)
    bins = np.arange(0, 700, 10.0)
    idx = np.digitize(rr[sel], bins)
    for n, ls in zip(names[:2], ("--", "-")):
        sm = out[n]
        for j, ch in ((2, "R"), (1, "G")):
            prof = np.array([sm[..., j][sel][idx == i].mean() for i in range(1, len(bins))])
            bg = float(np.median(sm[..., j][(yy > 0.15 * 1000 / PIXEL_UM) & (yy < 0.3 * 1000 / PIXEL_UM)]))
            ax.plot(bins[1:] - 5, prof - bg, color=COLOURS[ch], ls=ls, lw=1.6,
                    label=f"{ch}, {'rem-jet' if ls == '--' else 'removed'}")
    ax.axvline(hal.REMJET_REMOVED.critical_radius_um, color=TEXT2, lw=0.8, ls=":")
    ax.annotate("total reflection\nring 2t·tan θc", (hal.REMJET_REMOVED.critical_radius_um, 0.25),
                xytext=(8, 0), textcoords="offset points", fontsize=8, color=TEXT2)
    ax.set(xlim=(0, 690), ylim=(-0.02, 0.5), xlabel="distance from the light's centre (µm)",
           ylabel="Status M density above the surround")
    style(ax, "E  Halo around the +10-stop light")
    ax.legend(fontsize=8, frameon=False)

    # F: interlayer effect on the colour patches
    ax = fig.add_subplot(gs[1, 2])
    d_off, d_on = out[names[0]], out[names[2]]
    xs = np.arange(len(PATCHES))
    for j, ch in enumerate(colour.LAYERS):
        vals = []
        for i in range(len(PATCHES)):
            r, c = int(1.95 * 1000 / PIXEL_UM), int((0.55 + i * 0.82) * 1000 / PIXEL_UM)
            vals.append(float(np.mean(d_on[r - 20:r + 20, c - 20:c + 20, j] - d_off[r - 20:r + 20, c - 20:c + 20, j])))
        ax.bar(xs + (j - 1) * 0.26, vals, 0.24, color=COLOURS[ch], label=f"{ch} (Status M)")
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(xs, list(PATCHES), fontsize=8.5)
    ax.set_ylabel("density change with the preset")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.45 * (hi - lo))  # room for the legend above the bars
    style(ax, "F  Interlayer preset: colour patches (neutrals: 0)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")

    fig.suptitle("VISION3 500T 5219, Step 13: halation and interlayer effects (unfitted priors; mean dyes, "
                 "simple inversion, not the 2383 print)", fontsize=11, color=TEXT, x=0.01, y=0.97, ha="left")
    fig.savefig(OUT_PNG, dpi=110, bbox_inches="tight")
    print("wrote", OUT_PNG.relative_to(REPO))


if __name__ == "__main__":
    main()
