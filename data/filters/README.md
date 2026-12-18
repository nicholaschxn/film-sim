# Camera filters: KODAK WRATTEN 2 85 series

**Source:** Kodak, *KODAK WRATTEN 2 Optical Filter / Conversion 85 Series (Amber)*,
spectral transmittance sheet (one page, PDF created 2019-06-25):
<https://www.kodak.com/content/products-brochures/Film/Color-Conversion-Filters-85-Series-Spectral-Transmittance.pdf>.
It isn't redistributed here. To regenerate the CSV, download it to `datasheets/` and run
[`scripts/digitize_wratten85.py`](../../scripts/digitize_wratten85.py) (it needs
`pymupdf`, from `requirements-digitize.txt`).

**Why it's here:** Kodak rates VISION3 500T 5219 at EI 500 under 3200 K tungsten and EI
320 in daylight behind a No. 85 filter. The Step 10 checkpoint predicts the second rating
from the first through the film's spectral sensitivities, which needs the filter's
spectrum.

## File

`wratten_85_series.csv`: columns `filter`, `wavelength_nm`, `diffuse_density`,
`transmittance`. The filters are 85, 85B, 85C, 85N3, 85N6 and 85N9, at 400–700 nm every
10 nm.

## How it was read

The sheet is an Excel chart saved as a vector PDF. Each curve is a polyline of 31
points, so the values are read exactly from the PDF drawing commands; no pixels are
traced.
- Each curve's filter name comes from the legend, by matching line colour and dash pattern.
- The wavelength axis is set by the curves' end points (400 and 700 nm). The tick labels
  agree within 0.15 pt (0.08 nm).
- The density axis is set by the bottom and top gridlines (D 0 and 3). The right axis's
  labels agree within 0.4 pt.
- PDF coordinates jitter by about 0.02 nm, so wavelengths are snapped to the 10 nm
  steps Excel plotted.

## Caveats

- **Typical, not standard.** Kodak notes the curves are typical of production coatings.
  A given filter (or a modern gel or glass equivalent from another maker) will differ.
- **400–700 nm only.** `filmsim.layers.filter_transmittance` holds the end values
  constant outside that range. The film's blue-sensitive layer responds from 370 nm,
  where the No. 85 absorbs strongly, so its 400 nm value (T = 0.06) is used for
  370–400 nm.
- **Check:** under a 5500 K blackbody the No. 85 passes 63.3% of the light photopically,
  −0.66 stop. Kodak's filter factor is ⅔ stop. (85B: −0.82 stop; 85C: −0.48 stop.)
