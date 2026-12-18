#!/usr/bin/env python
"""Develop a RAW photo on simulated EASTMAN DOUBLE-X 5222.

    python develop.py raw/photo.dng                    # → out/photo_5222.tif
    python develop.py raw/photo.dng --preview --jpeg   # seconds: statistical grain, binned 4 x 4
    python develop.py raw/photo.dng --jpeg --bin 4     # every crystal, at a quarter resolution
    python develop.py raw/photo.dng --crop 3000,2000,1024,1024 --ev +0.7

See filmsim/pipeline.py for the exposure anchor and the scan curve.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _crop(s: str) -> tuple[int, int, int, int]:
    v = tuple(int(x) for x in s.split(","))
    if len(v) != 4:
        raise argparse.ArgumentTypeError("crop is x,y,width,height")
    return v


def main(argv=None):
    from filmsim import pipeline

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path, help="RAW file (DNG or anything LibRaw reads)")
    ap.add_argument("-o", "--output", type=Path, help="output TIFF (default out/<name>_5222.tif)")
    ap.add_argument("--jpeg", nargs="?", const=True, default=None,
                    help="also write an 8-bit JPEG preview (optionally give its path)")
    ap.add_argument("--time", type=float, default=pipeline.DEFAULT_TIME_MIN,
                    help="development time in D-96 at 21 °C: 4, 5, 6.5, 9 or 12 min (default 6.5)")
    ap.add_argument("--ei", type=float, default=None, help="meter exposure index (default: datasheet 250)")
    ap.add_argument("--ev", type=float, default=0.0, help="exposure offset in stops from the averaging meter")
    ap.add_argument("--seed", type=int, default=0, help="film seed (which grains)")
    ap.add_argument("--bin", type=int, default=None,
                    help="average N x N RAW pixels first (same film size; default 1, or 4 with --preview)")
    ap.add_argument("--preview", action="store_true",
                    help="statistical grain (same mean and covariance as the full render) instead of every crystal")
    ap.add_argument("--crop", type=_crop, help="x,y,width,height in output pixels; grains match the full frame")
    ap.add_argument("--no-spread", action="store_true",
                    help="skip emulsion scattering/adjacency (the MTF), for comparison")
    ap.add_argument("--film-mm", type=float, default=pipeline.FILM_LONG_EDGE_MM,
                    help="film long edge in mm (default 36)")
    args = ap.parse_args(argv)

    from filmsim import rawfile

    binning = args.bin if args.bin is not None else (4 if args.preview else 1)
    out = args.output or Path("out") / f"{args.raw.stem}_5222{'_preview' if args.preview else ''}.tif"
    jpeg = None
    if args.jpeg:
        jpeg = out.with_suffix(".jpg") if args.jpeg is True else Path(args.jpeg)
    img = rawfile.load(args.raw)
    report = pipeline.develop(img, out, time_min=args.time, ei=args.ei, ev=args.ev, seed=args.seed,
                              binning=binning, crop=args.crop, film_long_edge_mm=args.film_mm, jpeg_path=jpeg,
                              use_spread=not args.no_spread, preview=args.preview)
    return report


if __name__ == "__main__":
    main()
