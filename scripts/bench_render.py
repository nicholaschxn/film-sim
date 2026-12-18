"""Step 8: benchmark the MLX renderer on a strip of a full frame.

Renders STRIP_ROWS full-width rows of a 36 mm-wide, 8064 px frame (4.46 µm/px, an iPhone
48 MP ProRAW frame) at uniform exposures in the toe, middle and shoulder. Then reports
throughput and the projected time for the full 8064 x 6048 frame (time ∝ film area).

Usage: python scripts/bench_render.py [--rows N] [--repeat N]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from filmsim import fit, model, pipeline, render_mlx  # noqa: E402

FULL_W, FULL_H = 8064, 6048
NET_DENSITIES = (0.3, 1.0, 1.6)


def bench(rows: int = 128, repeat: int = 2, render=render_mlx.render, quiet=False):
    stock = fit.from_json(pipeline.TONE_FIT_JSON)
    pix = 36000.0 / FULL_W
    lat = min(pipeline.MAX_LATTICE, int(np.ceil(pix / 0.2 - 1e-9)))
    out = {}
    for nd in NET_DENSITIES:
        H = 10 ** model.log_exposure_for_net_density(nd, stock, 6.5)
        render(H, stock, 6.5, pix, shape=(16, 256), seed=1, lattice=lat)  # compile / warm up
        ts = []
        for r in range(repeat):
            t0 = time.perf_counter()
            render(H, stock, 6.5, pix, shape=(rows, FULL_W), origin_px=(1000, 0), seed=1 + r, lattice=lat)
            ts.append(time.perf_counter() - t0)
        t = min(ts)
        out[nd] = t * FULL_H / rows
        if not quiet:
            print(f"  net D {nd:.1f}: {rows * FULL_W / t / 1e6:6.2f} Mpx/s  → full frame {out[nd]:6.1f} s", flush=True)
    if not quiet:
        print(f"  mean projected full frame: {np.mean(list(out.values())):.1f} s")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=2)
    a = ap.parse_args()
    bench(a.rows, a.repeat)
