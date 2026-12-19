#!/usr/bin/env python
"""Develop a RAW photo on simulated EASTMAN DOUBLE-X 5222, or on KODAK VISION3 500T 5219
or 250D 5207 printed on VISION 2383.

    python develop.py raw/photo.dng                    # → out/photo_5222.tif
    python develop.py raw/photo.dng --preview --jpeg   # seconds: statistical grain, binned 4 x 4
    python develop.py raw/photo.dng --jpeg --bin 4     # every crystal, at a quarter resolution
    python develop.py raw/photo.dng --crop 3000,2000,1024,1024 --ev +0.7

    python develop.py raw/photo.dng --stock 5219 --preview --jpeg      # colour print, statistical grain, binned 4 x 4
    python develop.py raw/photo.dng --stock 5219 --preview --bin 1     # the same at full resolution (~1 min)
    python develop.py raw/photo.dng --stock 5219 --bin 2 --jpeg        # every crystal (slow: ~30 min full size)
    python develop.py raw/photo.dng --stock 5219 --print-points 0,-2,1 # printer-light trims B,G,R (+ = darker)
    python develop.py raw/photo.dng --stock 5219 --remjet --halation-strength 1 --interlayer off  # plain 5219
    python develop.py raw/photo.dng --stock 5219 --preview --grade --jpeg  # scan + automatic lab grade
    python develop.py raw/photo.dng --stock 5207 --preview --jpeg      # 250D (daylight film), same options
    python develop.py raw/photo.dng --stock 5207 --filter 80A --preview  # 250D under tungsten, behind an 80A

See filmsim/pipeline.py (5222) and filmsim/pipeline_colour.py (5219, 5207) for the exposure
anchor, the scan curve and the print.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _crop(s: str) -> tuple[int, int, int, int]:
    v = tuple(int(x) for x in s.split(","))
    if len(v) != 4:
        raise argparse.ArgumentTypeError("crop is x,y,width,height")
    return v


def _points(s: str) -> tuple[float, float, float]:
    v = tuple(float(x) for x in s.split(","))
    if len(v) == 1:
        v = v * 3
    if len(v) != 3:
        raise argparse.ArgumentTypeError("printer points are one number or B,G,R")
    return v


def main(argv=None):
    from filmsim import pipeline

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path, help="RAW file (DNG or anything LibRaw reads)")
    ap.add_argument("--stock", choices=("5222", "5219", "5207"), default="5222",
                    help="5222 (Double-X, B&W, default), 5219 (VISION3 500T) or 5207 (VISION3 250D), "
                         "the colour ones printed on 2383")
    ap.add_argument("-o", "--output", type=Path, help="output TIFF (default out/<name>_<stock>.tif)")
    ap.add_argument("--jpeg", nargs="?", const=True, default=None,
                    help="also write an 8-bit JPEG preview (optionally give its path)")
    ap.add_argument("--time", type=float, default=pipeline.DEFAULT_TIME_MIN,
                    help="development time in D-96 at 21 °C: 4, 5, 6.5, 9 or 12 min (default 6.5)")
    ap.add_argument("--ei", type=float, default=None,
                    help="meter exposure index (default: datasheet 250 for 5222, 500 for 5219, 250 for 5207)")
    ap.add_argument("--ev", type=float, default=0.0, help="exposure offset in stops from the averaging meter")
    ap.add_argument("--seed", type=int, default=0, help="film seed (which grains)")
    ap.add_argument("--bin", type=int, default=None,
                    help="average N x N RAW pixels first (same film size; default 1, or 4 with --preview)")
    ap.add_argument("--preview", action="store_true",
                    help="statistical grain (each layer's exact mean and pixel covariance) instead of every "
                         "crystal; binned 4 x 4 unless --bin is given")
    ap.add_argument("--crop", type=_crop, help="x,y,width,height in output pixels; grains match the full frame")
    ap.add_argument("--no-spread", action="store_true",
                    help="skip emulsion scattering/adjacency (the MTF), for comparison")
    ap.add_argument("--film-mm", type=float, default=pipeline.FILM_LONG_EDGE_MM,
                    help="film long edge in mm (default 36)")
    colour = ap.add_argument_group("colour options (5219, 5207)")
    colour.add_argument("--no-grain", action="store_true", help="mean dye amounts instead of rendered grain")
    colour.add_argument("--scan", action="store_true", help="simple scan of the negative instead of a 2383 print")
    colour.add_argument("--grade", type=float, nargs="?", const=0.5, default=None, metavar="STRENGTH",
                        help="scan with an automatic lab-scanner grade: levels from the photo, then an S-curve "
                             "of this strength (0..1, default 0.5); implies --scan")
    colour.add_argument("--print-points", type=_points, default=(0.0, 0.0, 0.0),
                        help="printer-light trims, one number or B,G,R (+ = more light = darker; 1 point = 0.025 log E)")
    colour.add_argument("--view", choices=("screen", "theatre"), default="screen",
                        help="how the print is seen: screen (default; the dark theatre carried to a dim room, "
                             "blacks stay black) or theatre (the bare print, darker shadows)")
    colour.add_argument("--flare", type=float, nargs="?", const=0.005, default=None,
                        help="add projection flare, a fraction of white (alone: 0.005, a typical theatre); "
                             "lifts blacks to grey")
    colour.add_argument("--surround-gamma", type=float, default=None,
                        help="override the screen view's surround exponent (1 = none)")
    colour.add_argument("--one-light", action="store_true",
                        help="print with the stock's LAD lights (5219: 3200 K, 5207: daylight) instead of timing "
                             "the print to the scene (daylight on 5219 then prints blue, tungsten on 5207 orange)")
    colour.add_argument("--interlayer", choices=("off", "kodak"), default="kodak",
                        help="interlayer (DIR) inhibition: the Kodak-gap preset (default; an unfitted prior) or off")
    remjet = colour.add_mutually_exclusive_group()
    remjet.add_argument("--remjet", dest="remjet", action="store_true", default=False,
                        help="keep the rem-jet backing, as Kodak sells VISION3 (almost no halation)")
    remjet.add_argument("--no-remjet", dest="remjet", action="store_false",
                        help="remove the rem-jet backing: strong red halation (the default)")
    colour.add_argument("--halation-strength", type=float, default=4.0, help="scale halation (default 4)")
    colour.add_argument("--filter", choices=("85", "85B", "85C", "80A"), default=None,
                        help="camera filter: WRATTEN 2 No. 85 (daylight on 5219) or 80A (tungsten on 5207)")
    args = ap.parse_args(argv)
    if args.stock in ("5219", "5207"):
        return _develop_colour(args)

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


def _develop_colour(args):
    from filmsim import pipeline_colour, rawfile

    binning = args.bin if args.bin is not None else (4 if args.preview else 1)
    grain = "none" if args.no_grain else "preview" if args.preview else "full"
    if args.grade is not None:
        args.scan = True
    tag = (f"_{args.stock}" + ("_graded" if args.grade is not None else "_scan" if args.scan else "")
           + {"full": "", "preview": "_preview", "none": "_nograin"}[grain])
    out = args.output or Path("out") / f"{args.raw.stem}{tag}.tif"
    jpeg = None
    if args.jpeg:
        jpeg = out.with_suffix(".jpg") if args.jpeg is True else Path(args.jpeg)
    process = pipeline_colour.make_process(interlayer=args.interlayer, remjet=args.remjet,
                                           halation_strength=args.halation_strength, spreads=not args.no_spread,
                                           film=args.stock)
    from dataclasses import replace

    from filmsim import print_2383

    viewing = print_2383.SCREEN if args.view == "screen" else print_2383.THEATRE
    if args.flare is not None or args.surround_gamma is not None:
        viewing = replace(viewing, name="custom",
                          flare=viewing.flare if args.flare is None else args.flare,
                          surround_gamma=viewing.surround_gamma if args.surround_gamma is None else args.surround_gamma)
    img = rawfile.load(args.raw)
    return pipeline_colour.develop(img, out, process=process, ei=args.ei, ev=args.ev,
                                   seed=args.seed, binning=binning, crop=args.crop, film_long_edge_mm=args.film_mm,
                                   output="scan" if args.scan else "print", print_points=args.print_points,
                                   timing="lad" if args.one_light else "scene", grade=args.grade, viewing=viewing,
                                   grain=grain, filter_name=args.filter, jpeg_path=jpeg)


if __name__ == "__main__":
    main()
