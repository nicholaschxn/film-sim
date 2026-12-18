"""Step 7: emulsion spread (scattering x adjacency) fitted to Kodak's MTF."""

import numpy as np
import pytest

from filmsim import datasheet, pipeline, spread

SP = spread.Spread.from_json(pipeline.MTF_FIT_JSON)


def datasheet_mtf():
    d = datasheet.load_csv(datasheet.DATA_DIR / "double_x_5222" / "mtf.csv")
    return np.asarray(d["frequency_cycles_per_mm"], float), np.asarray(d["response_percent"], float) / 100


def test_fit_matches_datasheet_and_json():
    f, m = datasheet_mtf()
    sp, err = spread.fit_mtf(f, m)
    assert err["max_rel_error"] < 0.06 and err["rms_rel_error"] < 0.025
    np.testing.assert_allclose(sp.scatter_sigma_um, SP.scatter_sigma_um, rtol=1e-3)
    np.testing.assert_allclose(sp.scatter_weight, SP.scatter_weight, rtol=1e-3, atol=1e-4)
    assert sp.adjacency_gain == pytest.approx(SP.adjacency_gain, rel=1e-3)
    assert sp.adjacency_sigma_um == pytest.approx(SP.adjacency_sigma_um, rel=1e-3)


@pytest.mark.parametrize("f", [5.0, 20.0, 50.0])
def test_filter_response_is_the_analytic_mtf(f):
    """A small sine through apply() comes out with modulation S(f)·A(f)."""
    pix = 0.5
    n = int(round(1000 / (f * pix))) * int(np.ceil(800 / (1000 / f)))  # whole periods, >= 0.8 mm
    x = (np.arange(n) + 0.5) * pix * 1e-3
    m = 0.01
    H = 0.05 * (1 + m * np.sin(2 * np.pi * f * x))[None, :].repeat(4, axis=0)
    out = SP.apply(H, pix, mode="wrap")[0]
    A = np.stack([np.ones_like(x), np.sin(2 * np.pi * f * x), np.cos(2 * np.pi * f * x)], 1)
    c, *_ = np.linalg.lstsq(A, out, rcond=None)
    assert np.hypot(c[1], c[2]) / c[0] / m == pytest.approx(SP.mtf(f), rel=0.01)


def test_crops_of_the_filter_are_exact():
    rng = np.random.default_rng(1)
    pix = 4.0
    H = np.exp(rng.normal(-3, 1, (420, 400)))
    full = SP.apply(H, pix)
    m = SP.margin_px(pix)
    y0, x0, h, w = 150, 160, 30, 40
    assert m <= min(y0, x0) and y0 + h + m <= H.shape[0] and x0 + w + m <= H.shape[1]
    sub = SP.apply(H[y0 - m:y0 + h + m, x0 - m:x0 + w + m], pix)[m:m + h, m:m + w]
    assert np.array_equal(sub, full[y0:y0 + h, x0:x0 + w])


def test_uniform_exposure_unchanged():
    H = np.full((50, 60), 0.03)
    np.testing.assert_allclose(SP.apply(H, 2.0), 0.03, rtol=1e-12)
