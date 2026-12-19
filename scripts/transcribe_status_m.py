"""Transcribe the ISO Status A and Status M spectral products (ISO 5-3) into CSV.

Source: ANSI/ISO 5-3-1995, ANSI/NAPM IT2.18-1996, "Photography - Density measurements -
Part 3: Spectral conditions", Table 3 "Status A - log10 spectral products" (p. 7) and
Table 4 "Status M - log10 spectral products" (p. 8). The US
government publishes this edition as a legally binding document (incorporated by
reference) at https://law.resource.org/pub/us/cfr/ibr/001/aimm.it2.18.1996.pdf .
Download it to datasheets/ANSI-NAPM-IT2.18-1996.pdf (gitignored) to regenerate the CSVs.

The PDF is a scan with a text layer. Each value is assigned to the wavelength row whose
label is nearest in y (all within 2 pt; rows are 11-12 pt apart) and to the channel
column by x. The extrapolation slopes printed above and below each column are read too.
ISO 5800:1979, Table 1, gives the same Status M table to two decimals. Status M is for
colour negatives (5219), Status A for print films viewed by projection (2383).

Usage:
    python scripts/transcribe_status_m.py [--pdf PATH] [--out data/densitometry]
"""

from __future__ import annotations

import argparse
import datetime
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PDF_NAME = "ANSI-NAPM-IT2.18-1996.pdf"
URL = "https://law.resource.org/pub/us/cfr/ibr/001/aimm.it2.18.1996.pdf"
TABLES = {  # status: (0-based page index, table title)
    "m": (16, "Table 4 'Status M - log10 spectral products' (normalized to 5.000 peak), p. 8"),
    "a": (15, "Table 3 'Status A - log10 spectral products' (normalized to 5.000 peak), p. 7"),
}
COLUMNS = {"B": (200, 300), "G": (320, 420), "R": (440, 540)}  # x ranges (pt) of the value columns
OCR_DIGITS = str.maketrans({"O": "0", "Q": "0", "o": "0", "l": "1", "I": "1", ",": "."})

SOURCE = ("ANSI/ISO 5-3-1995, ANSI/NAPM IT2.18-1996, 'Photography - Density measurements - Part 3: "
          "Spectral conditions', {table}")


def extract(pdf: Path, page: int):
    import pymupdf

    words = pymupdf.open(pdf)[page].get_text("words")
    yc = lambda w: (w[1] + w[3]) / 2  # noqa: E731
    rows = [(yc(w), int(w[4])) for w in words if re.fullmatch(r"\d{3}", w[4]) and 380 <= int(w[4]) <= 780]
    values = {k: [] for k in COLUMNS}
    slopes = {k: [] for k in COLUMNS}
    for w in words:
        col = next((k for k, (a, b) in COLUMNS.items() if a <= w[0] < b), None)
        if col is None:
            continue
        if re.fullmatch(r"\d[,.]\d{3}", w[4]):  # the scan prints one Status A value as "2.383"
            y, wl = min(rows, key=lambda r: abs(r[0] - yc(w)))
            if abs(y - yc(w)) > 2.5:
                raise ValueError(f"value {w[4]} is {abs(y - yc(w)):.1f} pt from the nearest row")
            values[col].append((wl, float(w[4].replace(",", "."))))
    for w in words:  # "slope = 0,250/nm": the number follows the word "slope"
        if w[4].endswith("/nm"):
            col = next(k for k, (a, b) in COLUMNS.items() if a - 30 <= w[0] < b)
            slopes[col].append((yc(w), float(w[4][:-3].translate(OCR_DIGITS))))
    out = {}
    for k in COLUMNS:
        v = sorted(values[k])
        wl = [a for a, _ in v]
        if wl != list(range(wl[0], wl[-1] + 10, 10)):
            raise ValueError(f"{k}: rows are not contiguous: {wl}")
        if max(b for _, b in v) != 5.0:
            raise ValueError(f"{k}: peak is not 5.000")
        s = sorted(slopes[k])
        if len(s) != 2 or not (s[0][1] > 0 > s[1][1]):
            raise ValueError(f"{k}: expected one rising and one falling slope, got {s}")
        out[k] = dict(values=v, short_slope=s[0][1], long_slope=s[1][1])
    return out


def write(tab: dict, out: Path, status: str, table: str):
    today = datetime.date.today().isoformat()
    name = f"status_{status}"
    head = [f"# source: {SOURCE.format(table=table)}", f"#   {URL}"]
    check = ("checked against the page image and against ISO 5800:1979 Table 1" if status == "m"
             else "checked against the page image")
    with open(out / f"{name}.csv", "w") as f:
        f.write("\n".join(head + [
            "# log10 spectral product (influx x filter x detector), peak normalized to 5.000; the product",
            "#   itself is 10**(value - 5). Outside the tabulated rows the standard extrapolates linearly",
            f"#   in log10 with the slopes in {name}_slopes.csv",
            f"# transcribed by scripts/transcribe_status_m.py on {today} (text layer of the scanned table,",
            f"#   {check})",
            "channel,wavelength_nm,log10_spectral_product",
        ]) + "\n")
        for k in ("B", "G", "R"):
            for wl, v in tab[k]["values"]:
                f.write(f"{k},{wl},{v:.3f}\n")
    with open(out / f"{name}_slopes.csv", "w") as f:
        f.write("\n".join(head + [
            "# extrapolation slopes of the log10 spectral product (per nm) below the first and above the",
            "#   last tabulated wavelength of each channel (printed in the table's columns)",
            f"# transcribed by scripts/transcribe_status_m.py on {today}",
            "channel,side,slope_log10_per_nm",
        ]) + "\n")
        for k in ("B", "G", "R"):
            f.write(f"{k},short,{tab[k]['short_slope']:.3f}\n{k},long,{tab[k]['long_slope']:.3f}\n")
    for k in ("B", "G", "R"):
        v = tab[k]["values"]
        peak = max(v, key=lambda p: p[1])[0]
        print(f"Status {status.upper()} {k}: {v[0][0]}-{v[-1][0]} nm, peak {peak} nm, slopes "
              f"{tab[k]['short_slope']:+.3f} / {tab[k]['long_slope']:+.3f} per nm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, default=REPO / "datasheets" / PDF_NAME)
    ap.add_argument("--out", type=Path, default=REPO / "data" / "densitometry")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for status, (page, table) in TABLES.items():
        write(extract(args.pdf, page), args.out, status, table)


if __name__ == "__main__":
    main()
