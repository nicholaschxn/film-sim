"""Step 6 pipeline: exposure anchor, scan curve, DNG colour, and develop() on CPU."""

from pathlib import Path

import numpy as np
import pytest

from filmsim import fit, model, pipeline, rawfile, render_ref, spectral

STOCK = fit.from_json(pipeline.TONE_FIT_JSON)


def daylight_image(rgb01: np.ndarray) -> rawfile.LinearImage:
    """A synthetic linear image whose neutral (1,1,1) is 5500 K daylight with Y = 1."""
    xyz = spectral.blackbody_xyz(5500.0)
    cam_to_xyz = np.diag(xyz / xyz[1]) @ np.eye(3)  # camera (1,1,1) -> daylight white, Y = 1
    pixels = np.round(np.asarray(rgb01) * 65535).astype(np.uint16)
    return rawfile.LinearImage(pixels, 65535.0, cam_to_xyz, metadata={"source": "synthetic"})


def ref_renderer(H, stock, time_min, pixel_um, **kw):
    return render_ref.render(H, stock, time_min, pixel_um, sampling="lattice", **kw)


# --------------------------------------------------------------------------- anchor


def test_metered_exposure_iso2720():
    assert pipeline.metered_exposure(250) == pytest.approx(0.65 * 12.5 / 250)
    assert pipeline.datasheet_value("exposure_index_daylight") == 250


def test_uniform_grey_is_exposed_at_meter_point():
    img = daylight_image(np.full((8, 8, 3), 0.1))
    plan = pipeline.plan_exposure(img)
    H = plan.exposure(img.rgb())
    np.testing.assert_allclose(H, pipeline.metered_exposure(250), rtol=1e-5)
    plan2 = pipeline.plan_exposure(img, ev=1.0)
    np.testing.assert_allclose(plan2.exposure(img.rgb()), 2 * H, rtol=1e-6)


def test_meter_is_the_arithmetic_mean():
    a = np.full((8, 8, 3), 0.02)
    a[:, :4] = 0.18  # half the frame 9x brighter
    img = daylight_image(a)
    plan = pipeline.plan_exposure(img, meter_step=1)
    H = plan.exposure(img.rgb())
    np.testing.assert_allclose(H.mean(), pipeline.metered_exposure(250), rtol=1e-4)


def test_bin_pixels():
    a = np.arange(36, dtype=float).reshape(6, 6)
    b = pipeline.bin_pixels(a, 2)
    assert b.shape == (3, 3) and b[0, 0] == pytest.approx((0 + 1 + 6 + 7) / 4)


# --------------------------------------------------------------------------- scan


@pytest.mark.parametrize("t", [4.0, 6.5, 12.0])
def test_scan_curve_anchors(t):
    hm = pipeline.metered_exposure(250)
    c = pipeline.scan_curve(STOCK, t, hm)
    dm = model.density(np.array([np.log10(hm)]), STOCK, t)
    assert c.linear(dm)[0] == pytest.approx(0.18, abs=1e-6)  # metered grey stays 18%
    assert c.linear(np.array([c.d_base]))[0] == 0.0  # clear film is black
    assert c.linear(np.array([c.d_max]))[0] == pytest.approx(1.0, abs=1e-9)  # max density is white
    d = np.linspace(0, 3.5, 400)
    assert np.all(np.diff(c.linear(d)) >= 0)
    assert c.gamma == pipeline.printed_gamma(t)


# --------------------------------------------------------------------------- DNG colour


def test_mccamy_d65():
    assert rawfile.cct_mccamy(np.array([0.3127, 0.3290])) == pytest.approx(6504, abs=30)


def test_dng_matrix_interpolation_and_analog_balance():
    cm_a = np.array([[1.2, -0.3, -0.1], [-0.4, 1.3, 0.1], [-0.05, 0.2, 0.6]])
    cm_d65 = np.array([[0.9, -0.3, -0.1], [-0.4, 1.3, 0.1], [-0.1, 0.25, 0.5]])
    ab = np.array([2.0, 1.0, 1.5])
    tags = {"ColorMatrix1": cm_a.ravel(), "ColorMatrix2": cm_d65.ravel(), "CalibrationIlluminant1": 17,
            "CalibrationIlluminant2": 21, "AnalogBalance": ab}
    # choose the neutral that a 5000 K white produces, then check we recover ~5000 K
    target = 5000.0
    f = (1 / target - 1 / 6504) / (1 / 2856 - 1 / 6504)
    xyz_to_cam = np.diag(ab) @ (f * cm_a + (1 - f) * cm_d65)
    xyz_white = spectral.blackbody_xyz(target)
    # McCamy on the blackbody locus is accurate to ~±20 K here
    tags["AsShotNeutral"] = xyz_to_cam @ xyz_white
    m, cct = rawfile.dng_xyz_to_camera(tags)
    assert cct == pytest.approx(target, abs=40)
    cam_to_xyz = rawfile._normalise(np.linalg.inv(m), tags["AsShotNeutral"])
    n = tags["AsShotNeutral"] / tags["AsShotNeutral"].max()
    assert (cam_to_xyz @ n)[1] == pytest.approx(1.0)
    xyz = cam_to_xyz @ n
    np.testing.assert_allclose(xyz / xyz[1], xyz_white / xyz_white[1], rtol=0.02)


# --------------------------------------------------------------------------- develop (CPU reference)


def gradient_image(h=24, w=32):
    y = np.linspace(0.01, 0.5, w)[None, :] * np.linspace(0.5, 1.0, h)[:, None]
    return daylight_image(np.repeat(y[..., None], 3, axis=2))


def read_tiff(path):
    import tifffile

    return tifffile.imread(path)


def test_develop_writes_tiff_and_crop_matches(tmp_path: Path):
    img = gradient_image()
    kw = dict(film_long_edge_mm=0.064, renderer=ref_renderer, log=lambda *a: None)  # 2 µm px, lattice 10
    full = pipeline.develop(img, tmp_path / "full.tif", strip_rows=7, **kw)
    a = read_tiff(tmp_path / "full.tif")
    assert a.dtype == np.uint16 and a.shape == (24, 32)
    import tifffile

    with tifffile.TiffFile(tmp_path / "full.tif") as t:  # one description tag (macOS rejects duplicates)
        assert sum(tag.code == 270 for tag in t.pages[0].tags) == 1
        assert '"lattice": 10' in t.pages[0].description
    assert full.pixel_um == pytest.approx(2.0) and full.lattice == 10
    # brighter scene -> brighter positive (on average along the gradient)
    assert a[:, -4:].mean() > a[:, :4].mean()
    # a crop renders the same grains as the full frame, independent of strip size
    pipeline.develop(img, tmp_path / "crop.tif", crop=(5, 3, 20, 13), strip_rows=5, **kw)
    np.testing.assert_array_equal(read_tiff(tmp_path / "crop.tif"), a[3:16, 5:25])


def test_develop_with_spread_crop_and_strips_match(tmp_path: Path):
    """With the spread filters on, strips and crops still equal the full frame exactly."""
    from filmsim import spread

    sp = spread.Spread((1.0, 2.0), (0.5, 0.5), 0.3, 5.0)  # small kernels, so margins fit the test image
    yy, xx = np.indices((60, 80))
    y = 0.02 + 0.3 * ((xx // 9 + yy // 7) % 2)  # checkerboard: lots of edges for the filters
    img = daylight_image(np.repeat(y[..., None], 3, axis=2))
    kw = dict(film_long_edge_mm=0.08, renderer=ref_renderer, spread_model=sp, log=lambda *a: None)  # 1 µm px
    pipeline.develop(img, tmp_path / "full.tif", strip_rows=60, **kw)
    a = read_tiff(tmp_path / "full.tif")
    pipeline.develop(img, tmp_path / "crop.tif", crop=(30, 25, 20, 15), strip_rows=4, **kw)
    np.testing.assert_array_equal(read_tiff(tmp_path / "crop.tif"), a[25:40, 30:50])
    pipeline.develop(img, tmp_path / "nosp.tif", use_spread=False, strip_rows=60, **kw)
    assert not np.array_equal(read_tiff(tmp_path / "nosp.tif"), a)


def test_develop_jpeg(tmp_path: Path):
    pytest.importorskip("PIL")
    from PIL import Image

    img = gradient_image(8, 8)
    pipeline.develop(img, tmp_path / "x.tif", jpeg_path=tmp_path / "x.jpg", film_long_edge_mm=0.016,
                     renderer=ref_renderer, log=lambda *a: None)
    j = np.asarray(Image.open(tmp_path / "x.jpg"))
    assert j.shape == (8, 8) and j.dtype == np.uint8


# --------------------------------------------------------------------------- real RAWs (local only)

RAWS = sorted(Path("raw").glob("*.DNG")) if Path("raw").is_dir() else []


@pytest.mark.skipif(not RAWS, reason="no RAW files in raw/ (they are not committed)")
def test_load_local_raw():
    pytest.importorskip("rawpy")
    img = rawfile.load(RAWS[0])
    assert img.pixels.ndim == 3 and img.pixels.shape[2] == 3
    assert 2000 < img.neutral_cct_k < 10000
    neutral = rawfile.read_dng_tags(RAWS[0]).get("AsShotNeutral", np.ones(3))
    assert (img.camera_to_xyz @ (neutral / neutral.max()))[1] == pytest.approx(1.0, rel=1e-6)


def test_non_dng_white_balance_gives_the_scene_cct():
    """Non-DNG RAWs: the as-shot neutral is 1 / WB multipliers, and its CCT is the scene's."""
    from filmsim import units

    xyz_to_cam = np.array([[0.70, 0.10, -0.05], [-0.30, 1.20, 0.10], [-0.05, 0.25, 0.55]])  # a made-up camera
    for t in (3200.0, 5500.0, 7500.0):
        wl = np.arange(360.0, 831.0, 1.0)
        xyz = spectral.cmf_xyz(wl) @ units.blackbody(wl, t)
        wb = 1.0 / (xyz_to_cam @ xyz)  # multipliers that make this light's camera RGB neutral
        neutral, cct = rawfile.neutral_from_white_balance(xyz_to_cam, wb / wb[1])
        assert cct == pytest.approx(t, rel=0.02)  # McCamy's approximation
    _, cct = rawfile.neutral_from_white_balance(xyz_to_cam, np.zeros(3))
    assert cct == 6504.0  # no multipliers: D65
