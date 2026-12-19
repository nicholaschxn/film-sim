"""Read a RAW file as linear, scene-referred camera RGB plus a camera → CIE XYZ matrix.

Pixels come from ``rawpy`` (LibRaw):
* Linear DNGs (for example iPhone ProRAW: already demosaiced, three colours) are read
  from ``raw_image_visible``. LibRaw has applied the DNG LinearizationTable at that
  point, and nothing else.
* Other RAWs are demosaiced by ``rawpy.postprocess`` into camera colour, with unity
  white balance, linear gamma and no auto-brightening.
Either way the values are camera RGB divided by the white level, with no white balance,
no tone curve and no gamma.

Colour (DNG files) follows DNG 1.6 §6, "Mapping Camera Color Space to CIE XYZ Space":
* XYZ→camera = AnalogBalance · CameraCalibration · ColorMatrix(T).
* ColorMatrix(T) is interpolated in 1/T between the two calibration illuminants.
* T is the correlated colour temperature of the as-shot neutral, found by fixed-point
  iteration.
No chromatic adaptation is applied. The result is the scene's colorimetry under the
light it was actually lit by, which is what black-and-white film sees.

The matrix is scaled so that the as-shot neutral at the white level has Y = 1.
Non-DNG RAWs use LibRaw's built-in XYZ→camera matrix (Adobe coefficients, D65) instead.
That path is untested here because the sample RAWs are all DNG.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# DNG LightSource codes (EXIF) → correlated colour temperature, K
_ILLUMINANT_K = {
    1: 5500.0, 2: 4150.0, 3: 2856.0, 4: 5500.0, 9: 5500.0, 10: 6500.0, 11: 7500.0,
    12: 6430.0, 13: 5000.0, 14: 4150.0, 15: 3450.0, 16: 2856.0,  # 16 is approximate (warm white fl.)
    17: 2856.0, 18: 4874.0, 19: 6774.0, 20: 5503.0, 21: 6504.0, 22: 7504.0, 23: 5003.0, 24: 3200.0,
}

_TAG = {"ColorMatrix1": 50721, "ColorMatrix2": 50722, "CalibrationIlluminant1": 50778,
        "CalibrationIlluminant2": 50779, "CameraCalibration1": 50723, "CameraCalibration2": 50724,
        "AnalogBalance": 50727, "AsShotNeutral": 50728, "BaselineExposure": 50730}


@dataclass
class LinearImage:
    """Linear camera RGB (uint16, values / ``white`` in 0..1) and its colorimetry."""

    pixels: np.ndarray  # (H, W, 3) uint16 view, already rotated upright
    white: float  # value that corresponds to sensor clipping
    camera_to_xyz: np.ndarray  # 3x3; (pixels / white) → XYZ with the clipped neutral at Y = 1
    baseline_exposure_ev: float = 0.0  # DNG BaselineExposure (0 if absent)
    neutral_cct_k: float | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return self.pixels.shape[:2]

    def rgb(self, rows: slice = slice(None), cols: slice = slice(None), step: int = 1) -> np.ndarray:
        """float32 camera RGB in 0..1 for a region."""
        return self.pixels[rows, cols][::step, ::step].astype(np.float32) / np.float32(self.white)


def _rational(v) -> np.ndarray:
    a = np.asarray(v, float).ravel()
    return a[0::2] / a[1::2]


def read_dng_tags(path: Path) -> dict:
    """The DNG colour tags of IFD 0 (rationals decoded), or {} if the file is not a DNG."""
    import tifffile

    try:
        with tifffile.TiffFile(path) as t:
            tags = t.pages[0].tags
            if 50706 not in tags:  # DNGVersion
                return {}
            out = {}
            for name, code in _TAG.items():
                if code in tags:
                    v = tags[code].value
                    out[name] = int(v) if name.startswith("CalibrationIlluminant") else _rational(v)
            exif = tags[34665].value if 34665 in tags else {}
            out["exif"] = {k: exif[k] for k in ("ExposureTime", "FNumber", "ISOSpeedRatings", "LensModel")
                           if k in exif}
            for code, key in ((271, "Make"), (272, "Model")):
                if code in tags:
                    out["exif"][key] = tags[code].value
            return out
    except tifffile.TiffFileError:
        return {}


def _xy(xyz):
    return xyz[:2] / xyz.sum()


def cct_mccamy(xy) -> float:
    """Correlated colour temperature from chromaticity (McCamy 1992), clipped to 1500-25000 K."""
    n = (xy[0] - 0.3320) / (0.1858 - xy[1])
    return float(np.clip(449.0 * n**3 + 3525.0 * n**2 + 6823.3 * n + 5520.33, 1500.0, 25000.0))


def dng_xyz_to_camera(tags: dict) -> tuple[np.ndarray, float | None]:
    """XYZ→camera for the as-shot neutral (DNG 1.6 §6), and that neutral's CCT."""
    def mat(name, default=None):
        return tags[name].reshape(3, 3) if name in tags else default

    cm1, cm2 = mat("ColorMatrix1"), mat("ColorMatrix2")
    cc1, cc2 = mat("CameraCalibration1", np.eye(3)), mat("CameraCalibration2", np.eye(3))
    ab = np.diag(tags["AnalogBalance"]) if "AnalogBalance" in tags else np.eye(3)
    neutral = tags.get("AsShotNeutral", np.ones(3))
    if cm2 is None:
        return ab @ cc1 @ cm1, None
    t1 = _ILLUMINANT_K.get(tags.get("CalibrationIlluminant1", 17), 2856.0)
    t2 = _ILLUMINANT_K.get(tags.get("CalibrationIlluminant2", 21), 6504.0)
    if t1 > t2:
        t1, t2, cm1, cm2, cc1, cc2 = t2, t1, cm2, cm1, cc2, cc1

    def at(t):
        f = float(np.clip((1.0 / t - 1.0 / t2) / (1.0 / t1 - 1.0 / t2), 0.0, 1.0))
        return ab @ (f * cc1 + (1 - f) * cc2) @ (f * cm1 + (1 - f) * cm2)

    t = 5000.0
    for _ in range(50):
        t_new = cct_mccamy(_xy(np.linalg.solve(at(t), neutral)))
        if abs(t_new - t) < 0.1:
            t = t_new
            break
        t = t_new
    return at(t), t


def neutral_from_white_balance(xyz_to_cam: np.ndarray, wb) -> tuple[np.ndarray, float]:
    """As-shot camera neutral and its CCT from white-balance multipliers (non-DNG RAWs).

    The neutral is 1 / multipliers (the camera colour the camera balanced to white); its
    CCT (McCamy) is taken as the scene illuminant. Without multipliers: D65.
    """
    wb = np.asarray(wb, float)[:3]
    if np.all(wb > 0):
        neutral = 1.0 / wb
        return neutral, cct_mccamy(_xy(np.linalg.solve(xyz_to_cam, neutral)))
    return xyz_to_cam @ np.array([0.95047, 1.0, 1.08883]), 6504.0


def _normalise(cam_to_xyz: np.ndarray, neutral: np.ndarray) -> np.ndarray:
    """Scale so the neutral, scaled to touch the white level, has Y = 1."""
    n = np.asarray(neutral, float) / np.max(neutral)
    return cam_to_xyz / (cam_to_xyz @ n)[1]


def _rotate(a: np.ndarray, flip: int) -> np.ndarray:
    return {0: a, 3: np.rot90(a, 2), 5: np.rot90(a, 1), 6: np.rot90(a, -1)}.get(flip, a)


def load(path) -> LinearImage:
    import rawpy

    path = Path(path)
    tags = read_dng_tags(path)
    with rawpy.imread(str(path)) as r:
        flip = r.sizes.flip
        if r.raw_pattern is None and r.num_colors == 3 and r.raw_image_visible.ndim == 3:
            pixels = np.array(r.raw_image_visible[..., :3])  # linear DNG: copy out of LibRaw's buffer
            black = np.asarray(r.black_level_per_channel[:3], float)
            if np.any(black):
                pixels = np.clip(pixels.astype(np.int32) - black.astype(np.int32), 0, None).astype(np.uint16)
            white = float(r.white_level) - float(black.max())
        else:
            pixels = r.postprocess(output_color=rawpy.ColorSpace.raw, gamma=(1, 1), user_wb=[1, 1, 1, 1],
                                   no_auto_bright=True, output_bps=16, user_flip=0)
            white = 65535.0
        libraw_xyz_to_cam = np.array(r.rgb_xyz_matrix[:3], float)
        wb = np.asarray(r.camera_whitebalance[:3], float)  # as-shot multipliers (0 if absent)

    if tags and "ColorMatrix1" in tags:
        xyz_to_cam, cct = dng_xyz_to_camera(tags)
        neutral = tags.get("AsShotNeutral", np.ones(3))
    elif np.any(libraw_xyz_to_cam):
        xyz_to_cam = libraw_xyz_to_cam  # LibRaw's (Adobe) D65 matrix: one matrix, no interpolation
        neutral, cct = neutral_from_white_balance(xyz_to_cam, wb)
    else:
        raise ValueError(f"{path}: no colour matrix (neither DNG ColorMatrix nor a LibRaw camera matrix)")
    cam_to_xyz = _normalise(np.linalg.inv(xyz_to_cam), neutral)
    be = float(tags["BaselineExposure"][0]) if "BaselineExposure" in tags else 0.0
    meta = dict(tags.get("exif", {}))
    meta["source"] = path.name
    return LinearImage(_rotate(pixels, flip), white, cam_to_xyz, be, cct, meta)
