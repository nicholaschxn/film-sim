"""Step 16: VISION3 250D 5207 — the fitted stock, its daylight reference, printing and the pipeline."""

import json

import numpy as np
import pytest

from filmsim import colour, develop_colour as dc, fit_colour, layers, print_2383 as p23, pipeline_colour as pc
from filmsim import rawfile, stocks

FILM = "5207"


@pytest.fixture(scope="module")
def plain():
    return pc.make_process(film=FILM)


def test_stored_fit_rebuilds_and_meets_the_targets():
    """The stored parameter vector rebuilds the stored stock (a refit takes about an hour:
    ``scripts/fit_stock_colour.py --film 5207``), and the stored errors meet Step 11/12's targets."""
    path = dc.stock_json(FILM)
    doc = json.loads(path.read_text())
    assert doc["film"] == FILM
    cfg = fit_colour.ColourFitConfig(film=FILM, log_exposure_range=(-3.7, 1.1))
    rebuilt = fit_colour.unpack(np.array(list(doc["parameter_vector"].values())), cfg)
    stored = fit_colour.from_json(path)
    assert stored.film == rebuilt.film == FILM
    le = np.linspace(-3.6, 1.0, 9)
    np.testing.assert_allclose(colour.neutral_status_m(le, stored), colour.neutral_status_m(le, rebuilt), rtol=1e-12)
    assert max(doc["max_abs_density_error"].values()) < 0.05
    assert max(doc["granularity_rms_rel_error"].values()) < 0.10


def test_lad_prints_neutral_at_visual_density_one(plain):
    printer = pc.printer_for(plain)
    assert printer.film == FILM
    c = printer.print_dye_amounts(pc.grey_dye_amounts(plain))
    xyz = p23.print_xyz(c)
    lab = p23.lab(xyz, p23.print_white_xyz())
    assert -np.log10(xyz[1]) == pytest.approx(1.0, abs=1e-6)
    assert abs(lab[1]) < 1e-4 and abs(lab[2]) < 1e-4


def test_tungsten_needs_less_blue_more_red_light(plain):
    """Unfiltered 3200 K on a daylight film: the timer takes blue light out and adds red."""
    pts = pc.points_from_lad(pc.printer_for(plain, cct_k=3200.0), plain)
    assert pts[0] < -5 and pts[2] > 0


def test_80a_brings_tungsten_back_near_the_lad_lights(plain):
    """Behind the 80A, at Kodak's EI 64, a 3200 K grey prints within a few points of LAD."""
    pts = pc.points_from_lad(pc.printer_for(plain, ei=64.0, cct_k=3200.0, filter_name="80A"), plain)
    unfiltered = pc.points_from_lad(pc.printer_for(plain, cct_k=3200.0), plain)
    assert np.abs(pts).max() < 4 and np.abs(pts).max() < 0.5 * np.abs(unfiltered).max()


def scene_image(rgb01, cct_k=5500.0):
    up, _ = layers.exposure_table(cct_k)
    pixels = np.round(np.clip(rgb01, 0, 1) * 65535.0).astype(np.uint16)
    return rawfile.LinearImage(pixels, 65535.0, np.diag(up.xyz_from_rgb @ np.ones(3)), neutral_cct_k=cct_k,
                               metadata={"source": "synthetic"})


def test_pipeline_grey_frame_prints_lad_grey(plain, tmp_path):
    import tifffile

    img = scene_image(np.full((24, 32, 3), 0.2))
    rep = pc.develop(img, tmp_path / "g.tif", process=plain, grain=False, film_long_edge_mm=2.0,
                     viewing=p23.THEATRE, log=lambda *a: None)
    assert rep.exposure["film"] == FILM and rep.exposure["ei"] == stocks.get(FILM).ei == 250.0
    out = tifffile.imread(tmp_path / "g.tif") / 65535.0
    lin = np.where(out <= 0.04045, out / 12.92, ((out + 0.055) / 1.055) ** 2.4)
    np.testing.assert_allclose(lin.mean(axis=(0, 1)), 0.112, atol=0.004)


def test_default_look_and_crops(tmp_path):
    import tifffile

    look = pc.default_process(film=FILM)
    assert look.film == FILM and np.asarray(look.interlayer.matrix).max() > 0
    rng = np.random.default_rng(3)
    a = 0.05 + 0.4 * rng.random((64, 96, 3))
    a[20:28, 40:48] = 1.0
    img = scene_image(a)
    kw = dict(process=look, grain="preview", film_long_edge_mm=1.5, strip_rows=24, log=lambda *a: None)
    pc.develop(img, tmp_path / "full.tif", **kw)
    pc.develop(img, tmp_path / "crop.tif", crop=(20, 10, 48, 40), **kw)
    full = tifffile.imread(tmp_path / "full.tif").astype(int)
    crop = tifffile.imread(tmp_path / "crop.tif").astype(int)
    assert np.abs(full[10:50, 20:68] - crop).max() <= 1
