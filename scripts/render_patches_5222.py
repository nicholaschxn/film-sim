"""Step 3 checkpoint: render uniform Double-X 5222 patches with the NumPy reference renderer.

Writes docs/images/grain_patches_5222.png: rows are three magnifications, columns are
three exposures (6.5 min development). Also checks that the same seed gives identical
output and a different seed does not.

Usage: python scripts/render_patches_5222.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from filmsim import fit, model, render_ref  # noqa: E402

TIME = 6.5
EXPOSURES = [-2.3, -1.6, -0.6]  # log10 lux-s: toe, mid, upper straight line
# (pixel pitch µm, label, crop size px, Monte Carlo samples per pixel). Pixels much
# larger than grains need many samples before the Monte Carlo noise drops below the
# grain noise (~2000 at 6 µm/px; see data README / CLAUDE.md).
SCALES = [
    (0.1, "0.1 µm/px: individual grains", 256, 16),
    (1.0, "1 µm/px", 256, 256),
    (6.0, "6 µm/px (24 MP on a 36 x 24 mm frame)", 128, 1024),
]


def main():
    stock = fit.from_json(REPO / "data/double_x_5222/tone_fit.json")
    fig, axs = plt.subplots(len(SCALES), len(EXPOSURES), figsize=(10, 10.6), dpi=130)
    for i, (pix, label, size, n) in enumerate(SCALES):
        for j, logH in enumerate(EXPOSURES):
            t0 = time.time()
            r = render_ref.render(10**logH, stock, TIME, pix, shape=(size, size), seed=1, n_samples=n)
            dt = time.time() - t0
            mean_d = -np.log10(r.transmittance.mean())
            model_d = float(model.density(np.array([logH]), stock, TIME)[0])
            ax = axs[i, j]
            ax.imshow(r.transmittance, resample=False, cmap="gray", vmin=0, vmax=10 ** (-stock.development(TIME).base_fog_density),
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            side = size * pix
            ax.set_title(f"log H = {logH}   D = {mean_d:.2f} (model {model_d:.2f})", fontsize=8)
            if j == 0:
                wide = f"{side:g} µm" if side < 1000 else f"{side / 1000:g} mm"
                ax.set_ylabel(f"{label}\n{size} px = {wide} wide, {n} samples/px", fontsize=8)
            print(f"{pix:>4} µm/px  log H {logH:5}: mean D {mean_d:.4f}  model {model_d:.4f}  "
                  f"pixel σ_D {r.density.std():.3f}  {dt:.1f} s")
    fig.suptitle("Double-X 5222, D-96 6½ min: NumPy reference render of uniform exposures\n"
                 "(negative transmittance; light = clear film)", fontsize=10)
    fig.tight_layout()
    out = REPO / "docs/images/grain_patches_5222.png"
    fig.savefig(out)
    print("wrote", out.relative_to(REPO))

    # determinism
    a = render_ref.render(10**-1.6, stock, TIME, 1.0, shape=(64, 64), seed=1)
    b = render_ref.render(10**-1.6, stock, TIME, 1.0, shape=(64, 64), seed=1)
    c = render_ref.render(10**-1.6, stock, TIME, 1.0, shape=(64, 64), seed=2)
    same = np.array_equal(a.transmittance, b.transmittance)
    differ = not np.array_equal(a.transmittance, c.transmittance)
    print(f"same seed identical: {same};  different seed differs: {differ}")


if __name__ == "__main__":
    main()
