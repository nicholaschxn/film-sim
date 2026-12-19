"""Step 14: Status A, the 2383 print model, printer lights, display and the colour pipeline."""

import numpy as np
import pytest

from filmsim import colour, densitometry, layers, print_2383 as p23, pipeline_colour as pc, rawfile


# --------------------------------------------------------------------------- Status A


def test_status_a_table_transcription():
    wl = np.array([440.0, 530.0, 620.0])
    logp = np.log10(densitometry.status_a_products(wl))  # (3 channels, 3 wavelengths), peak = 0
    np.testing.assert_allclose(np.diag(logp), 0.0, atol=1e-12)  # peaks at 440 / 530 / 620 nm
    # spot values of ISO 5-3 Table 3 (incl. the row printed "2.383")
    np.testing.assert_allclose(np.log10(densitometry.status_a_products(np.array([480.0, 570.0, 700.0])))
                               [[0, 1, 2], [0, 1, 2]] + 5.0, [2.989, 3.609, 2.383], atol=1e-9)


def test_status_a_of_flat_density_is_that_density():
    wl = np.arange(380.0, 781.0, 1.0)
    np.testing.assert_allclose(densitometry.status_a(np.full(wl.size, 0.7), wl), 0.7, atol=1e-9)


# --------------------------------------------------------------------------- 2383


def test_visual_neutral_is_density_one_under_xenon():
    """Kodak's visual neutral (a total density, D-min included) reads 1.0; the model's
    c = (1, 1, 1) on top of the derived D-min reproduces it, up to the D-min smoothing."""
    wl = p23.WL
    w = p23.xenon(wl) * p23.spectral.cmf_xyz(wl)[1]
    y = np.sum(w * 10.0 ** -p23.dye_curve("visual_neutral", wl)) / w.sum()
    assert -np.log10(y) == pytest.approx(1.0, abs=0.005)
    assert p23.visual_density(np.ones(3)) == pytest.approx(-np.log10(y), abs=0.003)


def test_tone_inversion_is_exact():
    x, c = p23.tone_table()
    cur = p23._curves()
    sa = p23.status_a_of_dyes(c)
    for k, layer in enumerate(colour.LAYERS):
        lx, d = cur[layer]
        inside = (x >= lx[0]) & (x <= lx[-1])
        np.testing.assert_allclose(sa[inside, k], np.interp(x[inside], lx, d), atol=1e-6)
    assert c.min() > -0.05 and c.max() < 4.5  # toe ~0 (fog), D-max plateau ~4.1–4.3


def test_lad_prints_neutral_at_visual_density_one():
    proc = pc.make_process()
    printer = pc.printer_for(proc)
    c = printer.print_dye_amounts(pc.grey_dye_amounts(proc))
    xyz = p23.print_xyz(c)
    lab = p23.lab(xyz, p23.print_white_xyz())
    assert -np.log10(xyz[1]) == pytest.approx(1.0, abs=1e-6)
    assert abs(lab[1]) < 1e-4 and abs(lab[2]) < 1e-4


def test_timed_print_neutralises_a_daylight_grey():
    proc = pc.make_process()
    printer = pc.printer_for(proc, cct_k=5500.0)
    c = printer.print_dye_amounts(pc.grey_dye_amounts(proc, cct_k=5500.0))
    lab = p23.lab(p23.print_xyz(c), p23.print_white_xyz())
    assert abs(lab[1]) < 1e-4 and abs(lab[2]) < 1e-4
    pts = pc.points_from_lad(printer, proc)
    assert pts[0] > 5 and pts[2] < 0  # more blue light, less red: daylight is bluer than 3200 K


def test_grey_scale_stays_near_neutral():
    """Recorded Step 14 result (not a tuned target): greys −6…+6 stops print within C* 6."""
    proc = pc.make_process()
    printer = pc.printer_for(proc)
    stops = np.arange(-6.0, 6.01, 0.5)
    c = printer.print_dye_amounts(pc.grey_dye_amounts(proc, stops=stops))
    lab = p23.lab(p23.print_xyz(c), p23.print_white_xyz())
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    assert chroma[stops <= 0].max() < 2.0
    assert chroma.max() < 6.0


def test_print_trims_move_density():
    proc = pc.make_process()
    lad = pc.grey_dye_amounts(proc)
    p0 = pc.printer_for(proc)
    darker = p0.trimmed((4, 4, 4))
    assert p23.visual_density(darker.print_dye_amounts(lad)) > p23.visual_density(p0.print_dye_amounts(lad)) + 0.1


def test_display_white_and_lad():
    m = p23.display_matrix(p23.print_white_xyz())
    np.testing.assert_allclose(m @ p23.print_white_xyz(), 1.0, atol=1e-6)
    proc = pc.make_process()
    rgb = p23.print_image(pc.grey_dye_amounts(proc)[None, None], pc.printer_for(proc))[0, 0]
    np.testing.assert_allclose(rgb, rgb.mean(), atol=2e-3)  # neutral
    assert rgb.mean() == pytest.approx(0.112, abs=0.005)  # 10^-1 of white, in display linear light


def test_lookup_tables_match_direct_computation():
    proc = pc.make_process()
    printer = pc.printer_for(proc)
    rng = np.random.default_rng(1)
    neg = rng.uniform(-0.1, 2.2, size=(40, 3))
    direct_c = printer.print_dye_amounts(neg)
    m = p23.display_matrix(p23.print_white_xyz())
    direct = p23.print_xyz(direct_c)
    lut = p23.print_image(neg[:, None, :], printer)[:, 0, :] @ np.linalg.inv(m).T  # back to XYZ
    np.testing.assert_allclose(lut, direct, rtol=4e-3)


# --------------------------------------------------------------------------- pipeline


def scene_image(rgb01: np.ndarray, cct_k: float = 5500.0) -> rawfile.LinearImage:
    """Camera RGB = illuminant-relative RGB: (1, 1, 1) is the illuminant's own white."""
    up, _ = layers.exposure_table(cct_k)
    pixels = np.round(np.clip(rgb01, 0, 1) * 65535.0).astype(np.uint16)
    return rawfile.LinearImage(pixels, 65535.0, np.diag(up.xyz_from_rgb @ np.ones(3)), neutral_cct_k=cct_k,
                               metadata={"source": "synthetic"})


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(7)
    a = 0.05 + 0.4 * rng.random((96, 128, 3))
    a[40:50, 60:70] = 1.0  # a highlight, so halation and adjacency have something to do
    return scene_image(a)


def test_pipeline_crop_matches_full_frame(scene, tmp_path):
    proc = pc.make_process(remjet=False)  # strong halation, to exercise the coarse grid
    kw = dict(process=proc, grain=False, film_long_edge_mm=1.5, strip_rows=32, log=lambda *a: None)
    pc.develop(scene, tmp_path / "full.tif", **kw)
    pc.develop(scene, tmp_path / "crop.tif", crop=(30, 20, 64, 50), **kw)
    import tifffile

    full = tifffile.imread(tmp_path / "full.tif").astype(int)
    crop = tifffile.imread(tmp_path / "crop.tif").astype(int)
    assert full.shape == (96, 128, 3) and crop.shape == (50, 64, 3)
    assert np.abs(full[20:70, 30:94] - crop).max() <= 1  # FFT rounding of halation only


def test_pipeline_grey_frame_prints_lad_grey(tmp_path):
    """A uniform frame is metered to H_m; timed to its illuminant, it prints neutral at
    visual density 1.0: display linear 0.112 in every channel."""
    img = scene_image(np.full((24, 32, 3), 0.2))
    rep = pc.develop(img, tmp_path / "g.tif", grain=False, film_long_edge_mm=2.0, log=lambda *a: None)
    import tifffile

    out = tifffile.imread(tmp_path / "g.tif") / 65535.0
    lin = np.where(out <= 0.04045, out / 12.92, ((out + 0.055) / 1.055) ** 2.4)
    expect = ((0.112 + p23.SCREEN.flare) / (1 + p23.SCREEN.flare)) ** p23.SCREEN.surround_gamma  # default view
    np.testing.assert_allclose(lin.mean(axis=(0, 1)), expect, atol=0.004)
    assert rep.printer["timing"] == "scene" and rep.printer["viewing"]["name"] == "screen"
    pc.develop(img, tmp_path / "t.tif", grain=False, film_long_edge_mm=2.0, viewing=p23.THEATRE, log=lambda *a: None)
    out = tifffile.imread(tmp_path / "t.tif") / 65535.0
    lin = np.where(out <= 0.04045, out / 12.92, ((out + 0.055) / 1.055) ** 2.4)
    np.testing.assert_allclose(lin.mean(axis=(0, 1)), 0.112, atol=0.004)  # the bare print


def test_scan_output_puts_grey_at_18_percent(tmp_path):
    img = scene_image(np.full((16, 16, 3), 0.2), cct_k=3200.0)
    pc.develop(img, tmp_path / "s.tif", grain=False, output="scan", film_long_edge_mm=2.0, log=lambda *a: None)
    import tifffile

    out = tifffile.imread(tmp_path / "s.tif") / 65535.0
    lin = np.where(out <= 0.04045, out / 12.92, ((out + 0.055) / 1.055) ** 2.4)
    np.testing.assert_allclose(lin.mean(axis=(0, 1)), 0.18, atol=0.005)


# --------------------------------------------------------------------------- automatic grade


def test_grade_curve():
    g = pc.Grade(0.1, 0.8, strength=0.5)
    x = np.linspace(0, 1, 201)
    y = g.apply(x)
    assert y[0] == 0.0 and y[-1] == 1.0
    assert np.all(np.diff(y) >= 0)
    np.testing.assert_allclose(g.apply(np.array([0.1, 0.45, 0.8])), [0.0, 0.5, 1.0], atol=1e-12)
    np.testing.assert_allclose(pc.Grade(0.0, 1.0, 0.0).apply(x), x)  # strength 0 = levels only


def test_auto_grade_levels_and_gain_cap():
    proc = pc.make_process()
    curves = pc.scan_curves(proc)
    hm = pc.pipeline.metered_exposure(pc.EI)
    rng = np.random.default_rng(2)
    H = hm * 2.0 ** rng.uniform(-6, 4, size=(64, 64, 1)) * np.ones(3)
    g = pc.auto_grade(H, proc, curves)
    enc = pc.p23.srgb_encode(pc.scan_image(proc.mean_dye_amounts(H), curves)) @ pc.LUMA
    lo, hi = np.percentile(enc, [pc.GRADE_BLACK_PCT, pc.GRADE_WHITE_PCT])
    assert g.black == pytest.approx(lo) and g.white == pytest.approx(hi)
    flat = pc.auto_grade(np.full((32, 32, 3), hm), proc, curves)  # a uniform frame: capped stretch
    assert flat.white - flat.black == pytest.approx(1.0 / pc.GRADE_MAX_GAIN)


def test_graded_crop_matches_full_frame(scene, tmp_path):
    kw = dict(grain=False, output="scan", grade=0.5, film_long_edge_mm=1.5, strip_rows=32, log=lambda *a: None)
    rep = pc.develop(scene, tmp_path / "full.tif", **kw)
    pc.develop(scene, tmp_path / "crop.tif", crop=(30, 20, 64, 50), **kw)
    import tifffile

    full = tifffile.imread(tmp_path / "full.tif").astype(int)
    crop = tifffile.imread(tmp_path / "crop.tif").astype(int)
    assert np.abs(full[20:70, 30:94] - crop).max() <= 1  # levels come from the whole frame
    assert rep.grade["strength"] == 0.5
    with pytest.raises(ValueError):
        pc.develop(scene, tmp_path / "x.tif", grain=False, grade=0.5, log=lambda *a: None)  # print + grade


# --------------------------------------------------------------------------- viewing


def test_viewing_keeps_white_and_chromaticity_and_lifts_black():
    white = p23.print_white_xyz()
    v = p23.Viewing(p23.PROJECTION_FLARE, p23.SCREEN.surround_gamma)
    np.testing.assert_allclose(v.apply(white, white), white, rtol=1e-12)  # white stays white
    np.testing.assert_allclose(p23.SCREEN.apply(np.zeros(3), white), 0.0)  # default screen view: black stays black
    proc = pc.make_process()
    c = pc.printer_for(proc).print_dye_amounts(pc.grey_dye_amounts(proc, stops=np.array([-6.0, -2.0, 0.0, 2.0])))
    xyz = p23.print_xyz(c)
    seen = v.apply(xyz, white)
    xy = lambda a: a[..., :2] / a.sum(-1, keepdims=True)  # noqa: E731
    # surround alone keeps chromaticity exactly
    s = p23.Viewing(0.0, 0.9).apply(xyz, white)
    np.testing.assert_allclose(xy(s), xy(xyz), atol=1e-12)
    y = seen[:, 1] / white[1]
    assert y[0] > 0.9 * v.flare ** v.surround_gamma  # the print's black now sits near the flare
    assert np.all(np.diff(y) > 0)  # order kept
    np.testing.assert_allclose(p23.THEATRE.apply(xyz, white), xyz)


def test_print_image_viewing_matches_direct():
    proc = pc.make_process()
    printer = pc.printer_for(proc)
    neg = pc.grey_dye_amounts(proc, stops=np.array([-3.0, 0.0, 3.0]))
    white = p23.print_white_xyz()
    m = p23.display_matrix(white)
    direct = p23.SCREEN.apply(p23.print_xyz(printer.print_dye_amounts(neg)), white) @ m.T
    lut = p23.print_image(neg[:, None, :], printer, viewing=p23.SCREEN)[:, 0, :]
    np.testing.assert_allclose(lut, direct, rtol=5e-3)


def test_pipeline_preview_grain_crops_and_strips_match(scene, tmp_path):
    """Step 15: statistical grain is hashed per film pixel, so strips and crops join
    (to the halation FFT's ±1 code value) and the seed changes the grain."""
    import tifffile

    kw = dict(grain="preview", film_long_edge_mm=1.5, log=lambda *a: None)
    rep = pc.develop(scene, tmp_path / "full.tif", strip_rows=32, **kw)
    assert rep.grain == "preview" and set(rep.stage_seconds) >= {"exposure", "develop", "output"}
    full = tifffile.imread(tmp_path / "full.tif").astype(int)
    pc.develop(scene, tmp_path / "strips.tif", strip_rows=7, **kw)
    np.testing.assert_array_equal(tifffile.imread(tmp_path / "strips.tif"), full)
    pc.develop(scene, tmp_path / "crop.tif", crop=(30, 20, 64, 50), strip_rows=16, **kw)
    assert np.abs(full[20:70, 30:94] - tifffile.imread(tmp_path / "crop.tif").astype(int)).max() <= 1
    pc.develop(scene, tmp_path / "seed.tif", strip_rows=32, seed=1, **kw)
    other = tifffile.imread(tmp_path / "seed.tif").astype(int)
    nograin = dict(kw, grain="none")
    pc.develop(scene, tmp_path / "mean.tif", strip_rows=32, **nograin)
    mean = tifffile.imread(tmp_path / "mean.tif").astype(int)
    assert not np.array_equal(other, full)
    assert abs((full - mean).mean()) < 0.01 * 65535  # grain leaves the average alone
    assert (full - mean).std() > 0.002 * 65535


def test_default_look_is_the_chosen_one():
    """Since Step 15 the pipeline defaults to the interlayer preset, rem-jet removed and
    halation x 4; make_process() stays plain 5219."""
    from dataclasses import replace

    from filmsim import halation as hal

    look = pc.default_process()
    plain = pc.make_process()
    assert np.any(np.asarray(look.interlayer.matrix) > 0) and not np.any(np.asarray(plain.interlayer.matrix))
    assert look.halation.strength == 4.0 and plain.halation.strength == 1.0
    assert look.halation.remjet is False and plain.halation.remjet is True
    assert look.halation == replace(hal.REMJET_REMOVED, strength=4.0) and plain.halation == hal.REMJET
