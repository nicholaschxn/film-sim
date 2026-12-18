"""Measurements on rendered film: macro density (Step 4); granularity and MTF later (Step 7)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LN10 = np.log(10.0)


@dataclass(frozen=True)
class PatchDensity:
    density: float  # -log10(mean transmittance), i.e. what a large-aperture densitometer reads
    stderr: float  # standard error of `density` (block method)
    mean_transmittance: float
    stderr_transmittance: float
    blocks: int


def patch_density(transmittance: np.ndarray, blocks_per_side: int = 8) -> PatchDensity:
    """Macro density of a uniform patch, with a block-based standard error.

    The patch is cut into ``blocks_per_side**2`` equal blocks and the standard error
    of the mean transmittance is std(block means) / sqrt(n_blocks). The grain field's
    correlation length (a few µm) is far shorter than a block, so block means are
    effectively independent. The error then covers both grain noise and Monte Carlo
    sampling noise, including their spatial correlation, without modelling either.
    The density error comes from first-order propagation: se_D = se_T / (T ln 10).
    """
    T = np.asarray(transmittance, float)
    b = blocks_per_side
    h, w = (T.shape[0] // b) * b, (T.shape[1] // b) * b
    if h == 0 or w == 0:
        raise ValueError(f"patch {T.shape} too small for {b} x {b} blocks")
    means = T[:h, :w].reshape(b, h // b, b, w // b).mean(axis=(1, 3)).ravel()
    t = float(means.mean())
    se_t = float(means.std(ddof=1) / np.sqrt(means.size))
    return PatchDensity(-np.log10(t), se_t / (t * LN10), t, se_t, means.size)
