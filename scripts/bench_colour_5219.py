#!/usr/bin/env python
"""Step 15: time the colour pipeline (RAW → 5219 → 2383 print or scan) stage by stage.

    python scripts/bench_colour_5219.py raw/photo.dng [--full-crop 512]

Runs the CLI's modes on one RAW and prints a Markdown table of wall time per stage
(``ColourReport.stage_seconds``) and peak memory. Full grain (every crystal, MLX) is
timed on a centred crop at full resolution and projected to the frame by area, since a
48 MP frame takes about half an hour. Output images go to a temporary folder and are
deleted.
"""

from __future__ import annotations

import argparse
import resource
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from filmsim import pipeline_colour as pc, rawfile  # noqa: E402

LOOK = dict(interlayer="kodak", remjet=False, halation_strength=4.0)  # the look used for the photo batches


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path)
    ap.add_argument("--full-crop", type=int, default=512, help="side of the full-grain crop in pixels (0: skip)")
    args = ap.parse_args(argv)

    t = time.perf_counter()
    img = rawfile.load(args.raw)
    load_s = time.perf_counter() - t
    h, w = img.pixels.shape[:2]
    print(f"{args.raw.name}: {w} x {h} px ({w * h / 1e6:.1f} MP); RAW load {load_s:.1f} s\n")

    process = pc.make_process(**LOOK)
    modes = [
        ("no grain, bin 4", dict(grain="none", binning=4)),
        ("preview, bin 4", dict(grain="preview", binning=4)),
        ("preview, bin 4, graded scan", dict(grain="preview", binning=4, output="scan", grade=0.5)),
        ("no grain, bin 1", dict(grain="none", binning=1)),
        ("preview, bin 1", dict(grain="preview", binning=1)),
    ]
    if args.full_crop:
        c = args.full_crop
        modes.append((f"full grain, bin 1, {c}² crop", dict(grain="full", binning=1,
                                                            crop=((w - c) // 2, (h - c) // 2, c, c))))
    stages = ("exposure", "setup", "effects", "develop", "output", "strips_wall", "write")
    print("| mode | px | " + " | ".join(stages) + " | total (s) | peak GB |")
    print("|---|---|" + "---|" * (len(stages) + 2))
    with tempfile.TemporaryDirectory() as tmp:
        for name, kw in modes:
            rep = pc.develop(img, Path(tmp) / "bench.tif", process=process, log=lambda *a: None, **kw)
            st = rep.stage_seconds
            ph, pw = rep.shape
            print(f"| {name} | {pw} x {ph} | " + " | ".join(f"{st[s]:.1f}" for s in stages)
                  + f" | {rep.seconds:.1f} | {peak_gb():.1f} |", flush=True)
            if kw["grain"] == "full":
                frame = (h * w) / (ph * pw)
                dev = st["develop"] * frame
                print(f"\nfull grain projected to the whole frame: develop ≈ {dev:.0f} s "
                      f"({dev / 60:.0f} min; {st['develop'] / (ph * pw / 1e6):.0f} s per MP)")


if __name__ == "__main__":
    main()
