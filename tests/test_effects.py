"""Step 13: halation and interlayer effects (unfitted priors)."""

import numpy as np
import pytest

from filmsim import colour, develop_colour as dc, fit_colour, halation as hal, interlayer as il

TARGET = 0.05


@pytest.fixture(scope="module")
def proc():
    return dc.load_5219()


# --------------------------------------------------------------------------- halation


def test_kernel_holds_the_reflected_energy():
    for h in (hal.REMJET, hal.REMJET_REMOVED):
        assert h.kernel(5.0).sum() == pytest.approx(h.reflected_fraction()["total"], rel=1e-3)


def test_total_reflection_without_remjet():
    h = hal.REMJET_REMOVED
    n = h.refractive_index
    assert h.reflectance(np.arcsin(1 / n) + 1e-6) == 1.0
    assert h.reflectance(0.0) == pytest.approx(((n - 1) / (n + 1)) ** 2)
    # Lambertian light beyond the critical angle is a share 1 − 1/n² of the total; the tail
    # beyond max_radius_um is dropped
    th_max = np.arctan(h.max_radius_um / (2 * h.base_thickness_um))
    tir = (1 - 1 / n**2) - np.cos(th_max) ** 2
    assert h.reflected_fraction()["diffuse"] > h.diffuse_fraction * tir
    assert h.critical_radius_um == pytest.approx(2 * 130 * np.tan(np.arcsin(1 / 1.48)))


def test_remjet_halation_is_negligible():
    assert np.all(np.log10(hal.REMJET.uniform_gain()) < 2e-4)
    assert np.log10(hal.REMJET_REMOVED.uniform_gain()[2]) > 0.02


def test_uniform_field_gets_the_uniform_gain():
    H = np.full((32, 32, 3), 0.01)
    out = hal.REMJET_REMOVED.apply(H, 20.0, mode="wrap")
    np.testing.assert_allclose(out[16, 16], 0.01 * hal.REMJET_REMOVED.uniform_gain(), rtol=1e-4)  # pixel sampling


def test_halation_is_red_and_green_only():
    H = np.zeros((101, 101, 3))
    H[50, 50] = 1.0
    out = hal.REMJET_REMOVED.apply(H, 10.0, mode="constant")
    ring = out[50, 50 + int(round(hal.REMJET_REMOVED.critical_radius_um / 10.0)) + 2]
    assert ring[0] == 0 and ring[2] > ring[1] > 0


def test_halation_crops_match_the_frame():
    """A region rendered from an input window with margin_px around it equals the same region
    of the full frame (to FFT rounding)."""
    rng = np.random.default_rng(1)
    h = hal.REMJET_REMOVED
    px = 25.0
    m = h.margin_px(px)
    H = 10 ** rng.uniform(-3, 0, (2 * m + 50, 2 * m + 60, 3))
    full = h.apply(H, px)
    r0, r1, c0, c1 = m + 10, m + 40, m + 15, m + 55
    crop = h.apply(H[r0 - m:r1 + m, c0 - m:c1 + m], px)[m:-m, m:-m]
    np.testing.assert_allclose(crop, full[r0:r1, c0:c1], rtol=1e-10)


# --------------------------------------------------------------------------- interlayer


def test_interlayer_leaves_neutral_scenes_unchanged(proc):
    inter = il.Interlayer(((0, 0.6, 0.6), (0.3, 0, 0.3), (0.2, 0.2, 0)), 10.0)
    rng = np.random.default_rng(2)
    H = np.repeat(10 ** rng.uniform(-3, 0.5, (48, 48, 1)), 3, axis=-1)
    np.testing.assert_array_equal(inter.apply(H, proc.stock, 4.0), H)


def test_off_is_the_identity(proc):
    H = 10 ** np.random.default_rng(3).uniform(-3, 0, (16, 16, 3))
    np.testing.assert_array_equal(il.OFF.apply(H, proc.stock, 4.0), H)


def test_inhibition_saturates_a_red_patch(proc):
    inter = il.Interlayer(((0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)), 0.0)
    h = np.array([0.25, 0.25, 4.0]) * 0.02
    out = inter.apply(np.broadcast_to(h, (4, 4, 3)), proc.stock, 4.0)[0, 0]
    assert out[0] < h[0] and out[1] < h[1]  # the red layer's extra development holds back B and G
    assert out[2] > h[2]  # and B, G developing less than a neutral releases R


def test_kodak_gap_preset_reproduces_the_narrow_band_gaps(proc):
    preset = il.kodak_gap_preset(proc.stock)
    m = np.asarray(preset.matrix)
    assert np.all(m >= 0) and np.all(np.diag(m) == 0)
    target = il.kodak_gaps()
    for k in range(2):  # blue and green need inhibition
        assert il.narrow_band_gap(proc.stock, preset, layer=k) == pytest.approx(target[k], abs=1e-4)
    assert m[0, 1] > m[1, 0] > 0  # strongest onto blue
    assert np.all(m[2] == 0)  # red: the gap needs no inhibition (clamped at 0)
    assert il.narrow_band_gap(proc.stock, il.OFF, layer=0) < 0 < target[0]


# --------------------------------------------------------------------------- the chain


def test_defaults_keep_the_curves_within_target(proc):
    curves = fit_colour.load_curves(fit_colour.ColourFitConfig())
    gain = proc.halation.uniform_gain()
    for j, ch in enumerate(colour.LAYERS):
        x, d = curves[ch]
        E = (10.0 ** x)[:, None] * gain  # uniform neutral fields; interlayer is off by default
        assert not proc.interlayer.active
        sm = colour.status_m_from_amounts(proc.mean_dye_amounts(E))[:, j]
        assert np.max(np.abs(sm - d)) < TARGET


def test_chain_on_a_uniform_neutral_is_the_halation_gain(proc):
    H = np.full((24, 24, 3), 0.02)
    E = proc.with_(halation=hal.REMJET_REMOVED).effective_exposure(H, 50.0, mode="wrap")
    np.testing.assert_allclose(E[12, 12], 0.02 * hal.REMJET_REMOVED.uniform_gain(), rtol=1e-4)


def test_mean_dye_amounts_match_the_stock(proc):
    le = np.array([[-3.0, -1.5, 0.0]])
    np.testing.assert_allclose(proc.mean_dye_amounts(10.0**le), proc.stock.dye_amounts(le), atol=2e-5)
