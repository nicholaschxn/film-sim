"""MLX / Metal renderer (Step 5): the reference renderer as a GPU kernel.

The grains and sampling are the same as ``render_ref`` (see that module and
``grains.py``): the same hashes, cell grids, variates, development rule and sample
points. Only the evaluation order changes. Each GPU thread owns one output pixel. It
walks the cells whose crystals could reach the pixel and generates each crystal once.
Cheap tests run first (position, size, whether the disc touches the pixel's sample
footprint), and only then the threshold, exposure and photon draw. Each developed
disc is tested against the pixel's sample points, and covered points are recorded as
bits.

Sampling modes (as in ``render_ref``):
  * "lattice": a regular L x L grid of points per pixel (box aperture). L is set from
    a physical pitch, ``lattice_um`` (default 0.2 µm), unless given explicitly.
  * "gaussian": Newson Monte Carlo with hashed Gaussian offsets (``n_samples``).

Precision: the kernel works in float32. The incomplete-gamma code uses
``metal::precise`` log/exp. Metal's default versions are low precision even in MLX's
"safe" math mode, and made it about 1% wrong for thresholds above 10^4 photons.
Elsewhere (Box-Muller, radii) the default versions are accurate enough, and precise
maths there would cost about 40% in speed. Film coordinates reach tens of thousands of
µm, so crystal positions are formed *relative to the pixel*, with the cell size split
into hi + lo parts, which keeps position errors around 1e-6 µm. The photon test
``u < P(Poisson(lam) >= a)`` is decided exactly by a Chernoff bound whenever the
answer is certain at the resolution of the hashed uniforms. Otherwise (Step 8) a
Peizer-Pratt normal approximation decides whenever u is more than PP_MARGIN = 3e-4
from it. Its error is at most 6e-5, measured on the GPU. Only the remaining cases
evaluate the exact regularized incomplete gamma function (series / continued fraction,
with a Stirling-form prefactor). The decision is the same as the exact one: 0 of 4e6
test cases differ, and it is about 17% faster.
Rare boundary cases can still round differently from the float64 reference;
tests/test_render_mlx.py bounds how often that happens.
"""

from __future__ import annotations

import math

import numpy as np

from . import grains as G
from .model import Stock
from . import render_ref as R
from .render_ref import CELL_FACTOR, FILTER_TAG, RenderResult

try:  # MLX is Apple-silicon only; CI imports this module without it
    import mlx.core as mx
except ImportError:  # pragma: no cover
    mx = None

DEFAULT_LATTICE_UM = 0.2  # sample pitch; pixel noise within ~2% of converged (see CLAUDE.md)
MAX_POPS = 4

# fp (float32) layout per population, then globals
_FP_POP = ["density", "r_med", "r_sig", "q", "sig_k", "k_med", "cell_hi", "cell_lo", "mean_count",
           "exp_neg_mean", "base_x", "base_y", "r_max", "fog", "tau"]
_NFP = len(_FP_POP)

_HEADER = r"""
constant float U23 = 1.1920928955078125e-07f;   // 2^-23
constant float TWO_PI = 6.283185307179586f;
constant float ZCLIP = 5.0f;
constant float LOG_U_MIN = -16.6355323f;        // log(0.5 * 2^-23): smallest hashed uniform
constant float REACH_EPS = 0.01f;               // µm of slack on the reach of a developed disc
constant float PP_MARGIN = 3e-4f;               // > 5x the Peizer-Pratt error (a >= 5), see pp_tail

inline uint triple32(uint x) {
    x ^= x >> 17; x *= 0xED5AD4BBu;
    x ^= x >> 11; x *= 0xAC4C1B51u;
    x ^= x >> 15; x *= 0x31848BABu;
    x ^= x >> 14;
    return x;
}
inline uint hstep(uint h, uint k) { return triple32(h ^ (k + 0x9E3779B9u + (h << 6) + (h >> 2))); }
inline float u_from(uint h) { return (float(h >> 9) + 0.5f) * U23; }

inline float log1p_(float t) {           // accurate log(1 + t)
    float u = 1.0f + t;
    if (u == 1.0f) return t;
    return metal::precise::log(u) * t / (u - 1.0f);
}

// log of x^a e^-x / Gamma(a), a >= 1 integer-valued
inline float log_prefactor(float a, float x) {
    if (a < 10.0f) {
        float lg = 0.0f;                     // lgamma(a) = log((a-1)!)
        for (int j = 2; j < int(a); ++j) lg += metal::precise::log(float(j));
        return a * metal::precise::log(x) - x - lg;
    }
    float t = (x - a) / a;
    float s = 1.0f / (12.0f * a) - 1.0f / (360.0f * a * a * a);
    return a * (log1p_(t) - t) + 0.5f * metal::precise::log(a) - 0.9189385332046727f - s;
}

// P(N >= a) for N ~ Poisson(lam), a >= 1 integer; regularized lower incomplete gamma P(a, lam).
// Returns exactly 0 or 1 when the true value is within e^-16.7 of it (beyond hashed-uniform resolution).
inline float poisson_tail_ge(float a, float lam) {
    if (!(lam > 0.0f)) return 0.0f;
    if (lam < a) {                           // Chernoff upper bound on P(N >= a)
        float lb = a - lam + a * metal::log(lam / a);     // default log: error << 0.5 margin
        if (lb < LOG_U_MIN - 0.5f) return 0.0f;
    } else {                                 // bound on P(N <= a - 1)
        float m = a - 1.0f;
        float lb = (m > 0.0f) ? (m - lam + m * metal::log(lam / m)) : -lam;
        if (lb < LOG_U_MIN - 0.5f) return 1.0f;
    }
    float lp = log_prefactor(a, lam);
    if (lam < a + 1.0f) {                    // series for P(a, x)
        float ap = a, del = 1.0f / a, sum = del;
        for (int n = 0; n < 200000; ++n) {
            ap += 1.0f; del *= lam / ap; sum += del;
            if (del < sum * 1e-8f) break;
        }
        return metal::min(sum * metal::precise::exp(lp), 1.0f);
    }
    // continued fraction for Q(a, x) (modified Lentz)
    float b = lam + 1.0f - a, c = 1.0f / 1e-30f, d = 1.0f / b, h = d;
    for (int n = 1; n < 200000; ++n) {
        float an = -float(n) * (float(n) - a);
        b += 2.0f;
        d = an * d + b; if (metal::fabs(d) < 1e-30f) d = 1e-30f;
        c = b + an / c; if (metal::fabs(c) < 1e-30f) c = 1e-30f;
        d = 1.0f / d;
        float del = d * c; h *= del;
        if (metal::fabs(del - 1.0f) < 1e-8f) break;
    }
    return metal::max(1.0f - metal::precise::exp(lp) * h, 0.0f);
}

// Peizer-Pratt normal approximation of P(N >= a), N ~ Poisson(lam) (Peizer & Pratt 1968, JASA 63).
// Max abs error vs the exact tail: 6e-5 for 5 <= a < 20, 3e-6 for a >= 20 (float64; float32
// evaluation adds ~1e-5). Used only to decide quickly; see developable().
inline float pp_tail(float a, float lam) {
    float k = a - 1.0f;
    float u = (k + 0.5f) / lam - 1.0f;                 // x - 1, x = (k + 1/2) / lam
    float g;
    if (metal::fabs(u) < 0.1f) {                       // series: no cancellation near x = 1
        g = u * (-1.0f / 3.0f + u * (1.0f / 6.0f + u * (-0.1f + u * (1.0f / 15.0f + u * (-1.0f / 21.0f
            + u * (1.0f / 28.0f - u / 36.0f))))));
    } else {
        float x = u + 1.0f;
        g = (1.0f - x * x + 2.0f * x * metal::log(x)) / (u * u);
    }
    float z = ((k - lam) + (2.0f / 3.0f + 0.02f / (k + 1.0f))) * metal::sqrt((1.0f + g) / lam);
    // P(N >= a) = Phi(-z) = erfc(z / sqrt 2) / 2  (erfc: Numerical Recipes erfcc, rel. error < 1.2e-7)
    float w = z * 0.7071067811865476f, aw = metal::fabs(w);
    float t = 1.0f / (1.0f + 0.5f * aw);
    float e = t * metal::exp(-aw * aw - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f
            + t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f
            + t * (-0.82215223f + t * 0.17087277f)))))))));
    return 0.5f * ((w >= 0.0f) ? e : 2.0f - e);
}

// Developed iff u < P(N >= a). Same decision as `u < poisson_tail_ge(a, lam)`, but the exact
// incomplete gamma (hundreds of iterations for large a) only runs when u lands within
// PP_MARGIN of the Peizer-Pratt value, i.e. for ~0.06% of the crystals that reach it.
inline bool developable(float a, float lam, float u) {
    if (!(lam > 0.0f)) return false;
    if (lam < a) {                                     // Chernoff shortcuts, as in poisson_tail_ge
        float lb = a - lam + a * metal::log(lam / a);
        if (lb < LOG_U_MIN - 0.5f) return false;
    } else {
        float m = a - 1.0f;
        float lb = (m > 0.0f) ? (m - lam + m * metal::log(lam / m)) : -lam;
        if (lb < LOG_U_MIN - 0.5f) return true;
    }
    if (a >= 5.0f) {
        float p = pp_tail(a, lam);
        if (u < p - PP_MARGIN) return true;
        if (u > p + PP_MARGIN) return false;
    }
    return u < poisson_tail_ge(a, lam);
}

constant float POISSON_SKIP_MEAN = 50.0f;      // larger crystal counts per cell skip the far left tail

// Poisson pmf at n >= 1 (Stirling series for log n!; relative error ~1e-6 in float32)
inline float poisson_pmf(int n, float mean) {
    float x = float(n);
    float lf = x * metal::precise::log(x) - x + 0.5f * metal::precise::log(6.283185307179586f * x)
             + 1.0f / (12.0f * x) - 1.0f / (360.0f * x * x * x);
    return metal::precise::exp(x * metal::precise::log(mean) - mean - lf);
}

inline float2 normal_pair(uint hprefix, uint sa, uint sb) {
    float u1 = u_from(hstep(hprefix, sa));
    float u2 = u_from(hstep(hprefix, sb));
    float rad = metal::sqrt(-2.0f * metal::log(u1));
    float ang = TWO_PI * u2;
    return float2(metal::clamp(rad * metal::cos(ang), -ZCLIP, ZCLIP),
                  metal::clamp(rad * metal::sin(ang), -ZCLIP, ZCLIP));
}

template <typename P>  // P: device or constant float pointer (MLX puts small inputs in constant memory)
inline float bilinear(P img, int h, int w, float fy, float fx) {
    fy = metal::clamp(fy, 0.0f, float(h - 1));
    fx = metal::clamp(fx, 0.0f, float(w - 1));
    int y0 = (h > 1) ? metal::min(int(metal::floor(fy)), h - 2) : 0;
    int x0 = (w > 1) ? metal::min(int(metal::floor(fx)), w - 2) : 0;
    float ty = (h > 1) ? fy - float(y0) : 0.0f;
    float tx = (w > 1) ? fx - float(x0) : 0.0f;
    int y1 = metal::min(y0 + 1, h - 1), x1 = metal::min(x0 + 1, w - 1);
    return (1.0f - ty) * ((1.0f - tx) * img[y0 * w + x0] + tx * img[y0 * w + x1])
         + ty * ((1.0f - tx) * img[y1 * w + x0] + tx * img[y1 * w + x1]);
}
"""

_SOURCE = r"""
    // template: NPOP, MODE (0 gaussian, 1 lattice), NS (samples, or lattice side), NW (bit words),
    //           COVER (1: one coverage mask per population, coverage-mode sublayers)
    uint idx = thread_position_in_grid.x;
    const int H = ip[0], W = ip[1];
    if (idx >= uint(H * W)) return;
    const uint seed = uint(ip[2]);
    const int gx0 = ip[3], gy0 = ip[4];
    const int EH = ip[5], EW = ip[6], EY = ip[7], EX = ip[8];   // exposure array dims, crop offset in it
    const int iy = int(idx) / W, ix = int(idx) % W;
    const int gx = gx0 + ix, gy = gy0 + iy;

    const float p = gp[0], g = gp[1], K = gp[2], fsig = gp[3];
    const float pxo = float(ix) * p, pyo = float(iy) * p;    // pixel origin, crop-relative µm

    // sample points relative to the pixel origin, and their bounding box
    constexpr int NPTS = (MODE == 1) ? NS * NS : NS;
    float fx0, fx1, fy0, fy1;
    thread float sx[(MODE == 1) ? 1 : NS];
    thread float sy[(MODE == 1) ? 1 : NS];
    if (MODE == 1) {
        fx0 = 0.0f; fx1 = p; fy0 = 0.0f; fy1 = p;
    } else {
        fx0 = 1e30f; fx1 = -1e30f; fy0 = 1e30f; fy1 = -1e30f;
        uint hp = hstep(hstep(hstep(hstep(0u, seed), uint(0xF117E7)), uint(gx)), uint(gy));
        for (int s = 0; s < NS; ++s) {
            float2 z = normal_pair(hstep(hp, uint(s)), 100u, 101u);   // (dy, dx)
            sy[(MODE == 1) ? 0 : s] = (0.5f + fsig * z.x) * p;
            sx[(MODE == 1) ? 0 : s] = (0.5f + fsig * z.y) * p;
            fx0 = metal::min(fx0, sx[(MODE == 1) ? 0 : s]); fx1 = metal::max(fx1, sx[(MODE == 1) ? 0 : s]);
            fy0 = metal::min(fy0, sy[(MODE == 1) ? 0 : s]); fy1 = metal::max(fy1, sy[(MODE == 1) ? 0 : s]);
        }
    }
    constexpr int NMASK = (COVER == 1) ? NPOP : 1;
    uint cov[NW * NMASK];
    for (int k = 0; k < NW * NMASK; ++k) cov[k] = 0u;
    const float lstep = p / float(NS);

    for (int pop = 0; pop < NPOP; ++pop) {
        const device float* f = fp + pop * NFP;
        const float density = f[0], r_med = f[1], r_sig = f[2], q = f[3], sig_k = f[4], k_med = f[5];
        const float cell_hi = f[6], cell_lo = f[7], mean_count = f[8], exp_neg_mean = f[9];
        const float base_x = f[10], base_y = f[11], r_max = f[12], fog = f[13];
        const int mo = (COVER == 1) ? pop * NW : 0;   // this population's coverage mask
        const int cxr = ip[9 + 2 * pop], cyr = ip[10 + 2 * pop];
        const float rdev = g * r_max;
        const float cell = cell_hi + cell_lo;
        // cell range (relative to cxr/cyr) that can reach the footprint. REACH_EPS covers
        // float32 rounding of the crop-relative coordinates (ulp ~0.004 µm at 36 mm).
        const float reach = rdev + REACH_EPS;
        int dcx0 = int(metal::floor((pxo + fx0 - reach - base_x) / cell));
        int dcx1 = int(metal::floor((pxo + fx1 + reach - base_x) / cell));
        int dcy0 = int(metal::floor((pyo + fy0 - reach - base_y) / cell));
        int dcy1 = int(metal::floor((pyo + fy1 + reach - base_y) / cell));
        for (int dcy = dcy0; dcy <= dcy1; ++dcy) {
            // cell origin relative to the pixel origin: base + dc * cell - pixel offset
            float oy = (metal::fma(float(dcy), cell_hi, -pyo) + float(dcy) * cell_lo) + base_y;
            for (int dcx = dcx0; dcx <= dcx1; ++dcx) {
                float ox = (metal::fma(float(dcx), cell_hi, -pxo) + float(dcx) * cell_lo) + base_x;
                uint hc = hstep(hstep(hstep(hstep(0u, seed), uint(pop)), uint(cxr + dcx)), uint(cyr + dcy));
                // crystal count: Poisson(mean_count) by inverse CDF (as grains.poisson_inverse)
                float u = u_from(hstep(hstep(hc, 0u), 0u));
                int n = 0; float pk = exp_neg_mean, cdf = pk;
                if (mean_count > POISSON_SKIP_MEAN) {
                    // e^-mean underflows float32 for mean > 87: start 7 sd below the mean, where
                    // P(N < n0) < 1e-10 is far below the hashed uniforms' resolution (6e-8)
                    n = int(metal::floor(mean_count - 7.0f * metal::sqrt(mean_count)));
                    pk = poisson_pmf(n, mean_count); cdf = pk;
                }
                while (u > cdf && n < 1000000) { n += 1; pk *= mean_count / float(n); cdf += pk; }
                for (int i = 0; i < n; ++i) {
                    uint hi_ = hstep(hc, uint(i));
                    float x = ox + u_from(hstep(hi_, 1u)) * cell;      // relative to pixel origin
                    float y = oy + u_from(hstep(hi_, 2u)) * cell;
                    // reject on position with the largest possible developed radius first
                    if (x + reach < fx0 || x - reach > fx1 || y + reach < fy0 || y - reach > fy1) continue;
                    float r = r_med * metal::exp(r_sig * normal_pair(hi_, 3u, 4u).x);
                    float R = g * r;
                    if (x + R < fx0 || x - R > fx1 || y + R < fy0 || y - R > fy1) continue;
                    float k = k_med * metal::exp(sig_k * normal_pair(hi_, 5u, 6u).x);
                    float Hx = bilinear(expo, EH, EW, (pyo + y) / p - 0.5f + float(EY), (pxo + x) / p - 0.5f + float(EX));
                    float lam = q * K * 3.14159265358979f * r * r * Hx;
                    float uph = u_from(hstep(hi_, 7u));
                    if (fog > 0.0f) {                  // fog crystal, else rescaled uniform (render_ref.fog_rescaled)
                        if (uph >= fog && !developable(metal::ceil(k), lam, (uph - fog) / (1.0f - fog))) continue;
                    } else if (!developable(metal::ceil(k), lam, uph)) continue;
                    float R2 = R * R;
                    if (MODE == 1) {
                        int j0 = metal::max(int(metal::ceil((x - R) / lstep - 0.5f)), 0);
                        int j1 = metal::min(int(metal::floor((x + R) / lstep - 0.5f)), NS - 1);
                        int i0 = metal::max(int(metal::ceil((y - R) / lstep - 0.5f)), 0);
                        int i1 = metal::min(int(metal::floor((y + R) / lstep - 0.5f)), NS - 1);
                        for (int ii = i0; ii <= i1; ++ii) {
                            float dy = (float(ii) + 0.5f) / float(NS) * p - y;
                            for (int jj = j0; jj <= j1; ++jj) {
                                float dx = (float(jj) + 0.5f) / float(NS) * p - x;
                                if (dx * dx + dy * dy <= R2) {
                                    int b = ii * NS + jj;
                                    cov[mo + (b >> 5)] |= (1u << (b & 31));
                                }
                            }
                        }
                    } else {
                        for (int s = 0; s < NS; ++s) {
                            float dx = sx[(MODE == 1) ? 0 : s] - x, dy = sy[(MODE == 1) ? 0 : s] - y;
                            if (dx * dx + dy * dy <= R2) cov[mo + (s >> 5)] |= (1u << (s & 31));
                        }
                    }
                }
            }
        }
    }
    if (COVER == 1) {                  // mean over points of the product of covered sublayers' transmittances
        float tsum = 0.0f;
        for (int b = 0; b < NPTS; ++b) {
            float t = 1.0f;
            for (int pop = 0; pop < NPOP; ++pop)
                if ((cov[pop * NW + (b >> 5)] >> (b & 31)) & 1u) t *= fp[pop * NFP + 14];
            tsum += t;
        }
        out[idx] = tsum / float(NPTS);
        return;
    }
    int covered = 0;
    for (int k = 0; k < NW; ++k) covered += metal::popcount(cov[k]);
    out[idx] = 1.0f - float(covered) / float(NPTS);
"""

_KERNEL = None


def _kernel():
    global _KERNEL
    if mx is None:
        raise RuntimeError("MLX is not available (Apple silicon only)")
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(
            name="filmsim_render",
            input_names=["expo", "fp", "gp", "ip"],
            output_names=["out"],
            source=_SOURCE.replace("NFP", str(_NFP)),
            header=_HEADER,
        )
    return _KERNEL


_TAIL_KERNEL = None


def poisson_tail_ge_gpu(a, lam) -> np.ndarray:
    """Evaluate the kernel's P(Poisson(lam) >= a) on the GPU (for testing)."""
    global _TAIL_KERNEL
    if mx is None:
        raise RuntimeError("MLX is not available")
    if _TAIL_KERNEL is None:
        _TAIL_KERNEL = mx.fast.metal_kernel(
            name="filmsim_poisson_tail", input_names=["a", "lam"], output_names=["out"], header=_HEADER,
            source="uint i = thread_position_in_grid.x; out[i] = poisson_tail_ge(a[i], lam[i]);")
    a, lam = np.broadcast_arrays(np.asarray(a, np.float32), np.asarray(lam, np.float32))
    out = _TAIL_KERNEL(inputs=[mx.array(a.ravel()), mx.array(lam.ravel())], grid=(a.size, 1, 1),
                       threadgroup=(64, 1, 1), output_shapes=[(a.size,)], output_dtypes=[mx.float32])[0]
    return np.asarray(out).reshape(a.shape)


def _helper_kernel(name, body, n_in):
    names = ["a", "lam", "u"][:n_in]
    return mx.fast.metal_kernel(name=name, input_names=names, output_names=["out"], header=_HEADER,
                                source="uint i = thread_position_in_grid.x; if (i >= a_shape[0]) return;\n" + body)


def pp_tail_gpu(a, lam) -> np.ndarray:
    """GPU Peizer-Pratt tail approximation, for tests."""
    k = _helper_kernel("filmsim_pp_tail", "out[i] = pp_tail(a[i], lam[i]);", 2)
    a, lam = np.broadcast_arrays(np.asarray(a, np.float32), np.asarray(lam, np.float32))
    return np.asarray(k(inputs=[mx.array(a.ravel()), mx.array(lam.ravel())], grid=(a.size, 1, 1),
                        threadgroup=(64, 1, 1), output_shapes=[(a.size,)], output_dtypes=[mx.float32])[0])


def developable_gpu(a, lam, u, exact: bool = False) -> np.ndarray:
    """GPU development decision (fast path, or exact=True for u < poisson_tail_ge), for tests."""
    body = ("out[i] = (u[i] < poisson_tail_ge(a[i], lam[i])) ? 1 : 0;" if exact
            else "out[i] = developable(a[i], lam[i], u[i]) ? 1 : 0;")
    k = _helper_kernel("filmsim_dev_exact" if exact else "filmsim_dev_fast", body, 3)
    a, lam, u = np.broadcast_arrays(*(np.asarray(v, np.float32) for v in (a, lam, u)))
    return np.asarray(k(inputs=[mx.array(a.ravel()), mx.array(lam.ravel()), mx.array(u.ravel())],
                        grid=(a.size, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(a.size,)],
                        output_dtypes=[mx.int32])[0]).astype(bool)


def _split32(v: float) -> tuple[float, float]:
    hi = float(np.float32(v))
    return hi, float(np.float32(v - hi))


def render(exposure, stock: Stock, time_min: float, pixel_um: float, shape: tuple[int, int] | None = None,
           origin_px: tuple[int, int] = (0, 0), seed: int = 0, n_samples: int = 32,
           filter_sigma_px: float = 0.5, sampling: str = "lattice", lattice: int | None = None,
           lattice_um: float = DEFAULT_LATTICE_UM, band_rows: int = 256,
           exposure_offset: tuple[int, int] = (0, 0)) -> RenderResult:
    """GPU render; arguments as ``render_ref.render``. Default sampling is "lattice".

    The image is processed in bands of ``band_rows`` rows. Each band is a crop with its
    own origin, and it is given the neighbouring exposure rows as a margin, so bands
    join exactly for any exposure map.
    """
    Hx, (h, w), (ey, ex) = R.exposure_array(exposure, shape, exposure_offset)
    scalar = Hx.size == 1
    # a one-element input would reach the kernel as a scalar, not a pointer; a constant
    # 2 x 2 array interpolates to the same value everywhere
    Hx = np.full((2, 2), Hx.flat[0], np.float32) if scalar else Hx.astype(np.float32)
    dev = stock.development(time_min)
    if dev.developed_radius_ratio > CELL_FACTOR:
        raise ValueError("developed radius ratio exceeds CELL_FACTOR")
    cover = bool(dev.coverage_density)
    if dev.opacity != 1.0 and not cover:
        raise NotImplementedError("the MLX renderer supports opaque grains or coverage sublayers only")
    if len(stock.populations) > MAX_POPS:
        raise ValueError(f"at most {MAX_POPS} grain populations")
    if sampling == "lattice":
        L = int(lattice) if lattice else max(1, math.ceil(pixel_um / lattice_um - 1e-9))
        mode, ns, npts = 1, L, L * L
    elif sampling == "gaussian":
        mode, ns, npts = 0, int(n_samples), int(n_samples)
    else:
        raise ValueError(f"unknown sampling {sampling!r}")
    nw = (npts + 31) // 32
    margin = R.exposure_margin_px(stock, time_min, pixel_um, sampling, filter_sigma_px)

    gp = np.array([pixel_um, dev.developed_radius_ratio, stock.photons_per_um2_per_lux_s, filter_sigma_px],
                  np.float32)
    kernel = _kernel()
    t_grain = np.empty((h, w), np.float32)
    for r0 in range(0, h, band_rows):
        r1 = min(h, r0 + band_rows)
        oy, ox = origin_px[0] + r0, origin_px[1]
        X0, Y0 = ox * pixel_um, oy * pixel_um  # band origin in film µm (float64)
        e0, e1 = max(0, ey + r0 - margin), min(Hx.shape[0], ey + r1 + margin)  # band + margin rows
        expo = Hx if scalar else Hx[e0:e1]
        eoff = (0, 0) if scalar else (ey + r0 - e0, ex)
        fp, ip = [], [r1 - r0, w, int(seed) & 0xFFFFFFFF, ox, oy, expo.shape[0], expo.shape[1], *eoff]
        if ip[2] >= 2**31:
            ip[2] -= 2**32  # store as int32 bit pattern
        for ip_, (pop, k_med) in enumerate(zip(stock.populations, dev.threshold_median, strict=True)):
            r_max = G.max_radius(pop.radius_median, pop.radius_sigma)
            cell = CELL_FACTOR * r_max
            cxr, cyr = math.floor(X0 / cell), math.floor(Y0 / cell)
            chi, clo = _split32(cell)
            mean = pop.density * cell * cell
            fp += [pop.density, pop.radius_median, pop.radius_sigma, pop.quantum_efficiency, pop.threshold_sigma,
                   k_med, chi, clo, mean, math.exp(-mean), cxr * cell - X0, cyr * cell - Y0, r_max,
                   dev.fog(ip_), dev.cover_transmittance(ip_) if cover else 0.0]
            ip += [cxr, cyr]
        out = kernel(
            inputs=[mx.array(np.ascontiguousarray(expo)), mx.array(np.array(fp, np.float32)),
                    mx.array(gp), mx.array(np.array(ip, np.int32))],
            template=[("NPOP", len(stock.populations)), ("MODE", mode), ("NS", ns), ("NW", nw),
                      ("COVER", int(cover))],
            grid=((r1 - r0) * w, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[((r1 - r0) * w,)],
            output_dtypes=[mx.float32],
        )[0]
        mx.eval(out)
        t_grain[r0:r1] = np.asarray(out).reshape(r1 - r0, w)

    t_grain = t_grain.astype(np.float64)
    t_total = t_grain * 10.0 ** (-dev.base_fog_density)
    t_floor = 0.5 / npts * 10.0 ** (-dev.base_fog_density)
    density = -np.log10(np.maximum(t_total, t_floor))
    return RenderResult(t_total, density, t_grain, pixel_um, tuple(origin_px),
                        {"sampling": sampling, "points_per_pixel": npts})
