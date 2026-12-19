# Densitometry: ISO Status M and Status A

Kodak measures colour-negative characteristic curves with **Status M** densitometry
(H-1-5219 calls it "ECN-2" densitometry) and print-film curves with **Status A**
(H-1-2383). Each status is defined by spectral products
(light source × filter × detector), one each for blue, green and red. A density is

    D = −log10( Σ Π(λ) T(λ) / Σ Π(λ) )

for a sample with spectral transmittance T(λ). `filmsim.densitometry` computes it, so
the colour tone model (Step 11) and the print model (Step 14) can derive R/G/B densities
from dye spectra instead of assuming them.

**Source:** ANSI/ISO 5-3-1995 (ANSI/NAPM IT2.18-1996), *Photography — Density
measurements — Part 3: Spectral conditions*, Table 4, p. 8 (Status M) and Table 3,
p. 7 (Status A). The US government publishes
this edition as a legally binding document:
<https://law.resource.org/pub/us/cfr/ibr/001/aimm.it2.18.1996.pdf>. To regenerate the
CSVs, download it to `datasheets/ANSI-NAPM-IT2.18-1996.pdf` and run
[`scripts/transcribe_status_m.py`](../../scripts/transcribe_status_m.py).

## Files

| File | Contents |
|---|---|
| `status_m.csv` | log10 spectral product (peak 5.000) per channel, every 10 nm: B 410–510, G 470–610, R 620–770 nm |
| `status_m_slopes.csv` | the standard's linear extrapolation slopes (log10 per nm) beyond each channel's rows |
| `status_a.csv` | the same for Status A: B 420–500 (peak 440), G 500–590 (peak 530), R 600–750 nm (peak 620) |
| `status_a_slopes.csv` | Status A extrapolation slopes: B +0.380 / −0.140, G +0.220 / −0.170, R +0.270 / −0.040 per nm |

## Notes

- The PDF is a scan with a text layer. Values are matched to wavelength rows by
  position, and the result was checked against the page image. ISO 5800:1979 Table 1
  repeats the same table to two decimals.
- Later editions (ISO 5-3:2009) interpolate the same 10 nm values to 1 nm in the log
  domain. Here, `filmsim.densitometry` interpolates linearly in the log domain.
- One Status A value (R, 700 nm) is printed "2.383" with a decimal point where the rest
  use a comma; the transcriber accepts both. The Status M CSVs regenerate byte-identical.
- **Check:** with these products, the spectral density of Kodak's 5219 midscale neutral
  gives B 1.575, G 1.337, R 0.851. All three fall on the 5219 characteristic curves at
  the same exposure (log E −1.61 ± 0.02).
- **Check (Status A):** Kodak's 2383 visual neutral, read under a 6500 K xenon prior, is
  visual density 1.000. Its Status A is 1.11 / 1.06 / 1.07, and the LAD patch printed by
  the model reads the same.
