"""IPL's Laplace-Hamming filter (/fft_laplace_hamming of IPL V5.42) computed with IPL's own arithmetic.

ipldt.ormir.lh_filter_core calls laplace_hamming() by default (lh.engine 'ipl' in ipldt.params).  The library FFT that
ipldt used before (scipy.fft in float32, or float64 as an opt-in) stays available as lh.engine 'fft'.

What IPL computes was established from IPL's outputs alone: float exports of the filter, run on the scanner on test
volumes, the statistics IPL prints in every processing log, and its help text.  Each step below is the only variant
tried that reproduces those outputs.

  padding    each axis to the next power of two; with d voxels to add, ceil(d / 2) go before the data, and the fill is
             the edge-exclusive mirror (numpy 'reflect').  An axis that is already a power of two is not padded.
  transform  complex radix-2 decimation in time on float32 data: bit reversal, then log2(n) butterfly stages, along x,
             then y, then z.  The twiddle factors are doubles from the trigonometric recurrence started from
             sin(theta / 2) and sin(theta), theta = -+6.28318530717959 / (2 h) (a 15-digit 2 pi).  One butterfly:
                 tr = fl32(wr * xr - wi * xi),  ti = fl32(wr * xi + wi * xr)     (products and sums in double)
                 x[j] = x[i] - t,  x[i] = x[i] + t                               (float32)
             The inverse uses the opposite sign and one division by the number of voxels at the end.
  filter     one float32 factor per frequency, applied to the real and to the imaginary part in float32:
                 f_i = fl32(k_i / L_i),  L_i = fl32(n_i * el_i)                  (k_i = signed integer frequency)
                 f2  = fl32(fl32(fl32(f_x^2) + fl32(f_y^2)) + fl32(f_z^2))
                 lp  = fl32(fl32(cut) * fl32(1 / el_z)),  r2 = fl32(f2 / fl32(lp * lp))
                 w   = (1 - amp / 2) + (amp / 2) * cos(3.1415926535898 * sqrt(r2))  (double), 0 where r2 >= 1
                 s   = 1 + fl32(fl32(eps) * fl32(f2 - 1))                         (double sum)
                 H   = fl32(fl32(4 pi^2) * s * w)
             fl32() is rounding to float32; the window's pi is a 14-digit constant.

Evidence: the output equals IPL's float export, value for value, on 42 volumes (54,517,867 values, none differ), the
largest a whole patella box of 748 x 353 x 170 voxels (padded to 1024 x 512 x 256); on the 137 validation scans and
one excluded scan, the minimum and the maximum of the output equal the values IPL prints in the scan's processing log;
and the thresholded result gives IPL's segmentation voxel for voxel on all 137 (with each scan's own script order,
see ipldt.ormir.ipl_seg_assembly).  The cut-off is the product with a float32 reciprocal, as IPL's run transcript
suggests ('nyquist phys' = 1 / (2 el_z), 'lp_phys_freq' = 2 cut x nyquist): the validation set holds three z element
sizes, and the quotient fl32(fl32(cut) / el_z) is one float32 step off for one of them.

Platform: the transform uses IEEE double products and sums and float32 rounding only, and its sine seeds come from a
table computed here with decimal arithmetic, so it does not depend on the math library.  The window's cosine does
(numpy's cos is not correctly rounded on every platform; on the one used here, about 3 % of the window's arguments
differ from the correctly rounded value in the last bit), which after the rounding of H to float32 can, rarely, move
one filter factor by one float32 step.  tests/test_laplace_hamming_ipl.py checks the output against digests of IPL's
exports on the machine it runs on.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

f32 = np.float32

TWO_PI_TRANSFORM = 6.28318530717959      # the transform's 2 pi: 15 significant digits
PI_WINDOW = 3.1415926535898              # the window's pi: 14 significant digits
PAD_OFFSETS = ("ceil", "floor")          # ceil = IPL's rule; floor = the rule ipldt shipped until 2026-09-17
SUPDIM_NONE = (1, 1, 1)                  # no support crop (Script 32: its /sup line is commented out)
SUPDIM_2022 = (4, 4, 1)                  # the 2022 evaluation script's '/sup -supdim_numbers 4 4 1' (x, y, z)

__all__ = ["laplace_hamming", "pad_plan", "next_pow2", "transform", "twiddles", "bit_reversal_swaps",
           "transfer_slab", "cutoff_frequency", "sup_support", "sup_box", "apply_support",
           "TWO_PI_TRANSFORM", "PI_WINDOW", "PAD_OFFSETS", "SUPDIM_NONE", "SUPDIM_2022"]


def _fl32(v):
    """round a double (scalar or array) to float32 and return it as a double again"""
    return np.asarray(v, np.float64).astype(np.float32).astype(np.float64)


def next_pow2(n):
    """the smallest power of two >= n (1 for n <= 1)"""
    n = int(n)
    p = 1
    while p < n:
        p *= 2
    return p


def pad_plan(shape, pad_offset="ceil"):
    """per axis, the (before, after) pad widths to the next power of two and the slices that crop the padded box back
    to the input.  pad_offset 'ceil' (IPL's rule): ceil(d / 2) voxels before the data; 'floor': d // 2 (the rule ipldt
    shipped until 2026-09-17, refuted against IPL, kept so that numbers computed under it stay reproducible)."""
    if pad_offset not in PAD_OFFSETS:
        raise ValueError(f"pad_offset must be one of {PAD_OFFSETS} (got {pad_offset!r})")
    widths, inner = [], []
    for n in shape:
        n = int(n)
        d = next_pow2(n) - n
        lo = d - d // 2 if pad_offset == "ceil" else d // 2
        widths.append((lo, d - lo))
        inner.append(slice(lo, lo + n))
    return widths, tuple(inner)


# ------------------------------------------------------------------------------------------------------ transform
def _sin_correctly_rounded(x):
    """sin(x) of a double x, correctly rounded to a double, from a 60-digit Taylor sum (|x| <= pi)"""
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 60
        x = Decimal(x)                                     # exact: every double is a finite decimal
        x2 = x * x
        term = total = x
        k = 1
        while abs(term) > Decimal(10) ** -55:
            term = -term * x2 / ((2 * k) * (2 * k + 1))
            total += term
            k += 1
        return float(total)                                # decimal -> double rounds correctly


def _build_seed_table(kmax=16):
    out = []
    for k in range(kmax):
        theta = TWO_PI_TRANSFORM / (2 * (1 << k))
        out.append((_sin_correctly_rounded(0.5 * theta), _sin_correctly_rounded(theta)))
    return tuple(out)


_SEEDS = _build_seed_table()                             # half-lengths 1 .. 2^15, i.e. transforms up to 65,536 points


def _sine_seeds(half, sign):
    """(sin(theta / 2), sin(theta)) for theta = sign * TWO_PI_TRANSFORM / (2 half), correctly rounded"""
    k = int(half).bit_length() - 1
    if k < len(_SEEDS):
        a, b = _SEEDS[k]
    else:
        theta = TWO_PI_TRANSFORM / (2 * half)
        a, b = _sin_correctly_rounded(0.5 * theta), _sin_correctly_rounded(theta)
    return (a, b) if sign > 0 else (-a, -b)


def twiddles(n, sign):
    """the twiddle factors of every stage of an n-point transform, concatenated: the stage of half-length h (1, 2, 4,
    ..., n / 2) occupies [h - 1, 2 h - 1).  Recurrence in double: w <- w + w * (wpr + i wpi), wpr = -2 sin^2(theta / 2),
    wpi = sin(theta)."""
    wr_all = np.zeros(max(n - 1, 1))
    wi_all = np.zeros(max(n - 1, 1))
    h = 1
    while h < n:
        s_half, s_full = _sine_seeds(h, sign)
        wpr = -2.0 * s_half * s_half
        wpi = s_full
        wr, wi = 1.0, 0.0
        for m in range(h):
            wr_all[h - 1 + m] = wr
            wi_all[h - 1 + m] = wi
            t = wr
            wr = t * wpr - wi * wpi + wr
            wi = wi * wpr + t * wpi + wi
        h *= 2
    return wr_all, wi_all


def bit_reversal_swaps(n):
    """the index pairs (i < j) that the bit-reversal permutation of n = 2^k points exchanges"""
    bits = int(n).bit_length() - 1
    out = []
    for i in range(n):
        j = int(format(i, "0{}b".format(bits))[::-1], 2) if bits else 0
        if j > i:
            out.append((i, j))
    return np.array(out, np.int64).reshape(-1, 2)


# fastmath stays off: no contraction into fused multiply-adds, which would change the rounding.
@njit(parallel=True, cache=True)
def _lines_x(re, im, wr_all, wi_all, swaps):
    nz, ny, n = re.shape
    for z in prange(nz):
        for y in range(ny):
            r = re[z, y]
            q = im[z, y]
            for p in range(swaps.shape[0]):
                i = swaps[p, 0]
                j = swaps[p, 1]
                t = r[i]
                r[i] = r[j]
                r[j] = t
                t = q[i]
                q[i] = q[j]
                q[j] = t
            h = 1
            while h < n:
                for m in range(h):
                    wr = wr_all[h - 1 + m]
                    wi = wi_all[h - 1 + m]
                    i = m
                    while i < n:
                        j = i + h
                        xr = np.float64(r[j])
                        xi = np.float64(q[j])
                        tr = np.float32(wr * xr - wi * xi)
                        ti = np.float32(wr * xi + wi * xr)
                        r[j] = r[i] - tr
                        q[j] = q[i] - ti
                        r[i] = r[i] + tr
                        q[i] = q[i] + ti
                        i += 2 * h
                h *= 2


@njit(parallel=True, cache=True)
def _lines_y(re, im, wr_all, wi_all, swaps):
    nz, n, nx = re.shape
    for z in prange(nz):
        for p in range(swaps.shape[0]):
            i = swaps[p, 0]
            j = swaps[p, 1]
            for x in range(nx):
                t = re[z, i, x]
                re[z, i, x] = re[z, j, x]
                re[z, j, x] = t
                t = im[z, i, x]
                im[z, i, x] = im[z, j, x]
                im[z, j, x] = t
        h = 1
        while h < n:
            for m in range(h):
                wr = wr_all[h - 1 + m]
                wi = wi_all[h - 1 + m]
                i = m
                while i < n:
                    j = i + h
                    for x in range(nx):
                        xr = np.float64(re[z, j, x])
                        xi = np.float64(im[z, j, x])
                        tr = np.float32(wr * xr - wi * xi)
                        ti = np.float32(wr * xi + wi * xr)
                        re[z, j, x] = re[z, i, x] - tr
                        im[z, j, x] = im[z, i, x] - ti
                        re[z, i, x] = re[z, i, x] + tr
                        im[z, i, x] = im[z, i, x] + ti
                    i += 2 * h
            h *= 2


@njit(parallel=True, cache=True)
def _lines_z(re, im, wr_all, wi_all, swaps):
    n, ny, nx = re.shape
    for y in prange(ny):
        for p in range(swaps.shape[0]):
            i = swaps[p, 0]
            j = swaps[p, 1]
            for x in range(nx):
                t = re[i, y, x]
                re[i, y, x] = re[j, y, x]
                re[j, y, x] = t
                t = im[i, y, x]
                im[i, y, x] = im[j, y, x]
                im[j, y, x] = t
        h = 1
        while h < n:
            for m in range(h):
                wr = wr_all[h - 1 + m]
                wi = wi_all[h - 1 + m]
                i = m
                while i < n:
                    j = i + h
                    for x in range(nx):
                        xr = np.float64(re[j, y, x])
                        xi = np.float64(im[j, y, x])
                        tr = np.float32(wr * xr - wi * xi)
                        ti = np.float32(wr * xi + wi * xr)
                        re[j, y, x] = re[i, y, x] - tr
                        im[j, y, x] = im[i, y, x] - ti
                        re[i, y, x] = re[i, y, x] + tr
                        im[i, y, x] = im[i, y, x] + ti
                    i += 2 * h
            h *= 2


def transform(re, im, sign):
    """IPL's transform, in place, on C-contiguous float32 (z, y, x) arrays whose sizes are powers of two: x, then y,
    then z.  sign -1 forward, +1 inverse (unnormalised)."""
    if re.dtype != np.float32 or im.dtype != np.float32 or not (re.flags.c_contiguous and im.flags.c_contiguous):
        raise ValueError("transform needs C-contiguous float32 arrays")
    nz, ny, nx = re.shape
    for n in (nz, ny, nx):
        if n & (n - 1):
            raise ValueError(f"every size must be a power of two, not {re.shape}")
    for n, lines in ((nx, _lines_x), (ny, _lines_y), (nz, _lines_z)):
        if n > 1:
            wr, wi = twiddles(n, sign)
            lines(re, im, wr, wi, bit_reversal_swaps(n))


# ------------------------------------------------------------------------------------------------------ filter
def cutoff_frequency(cut, el_z):
    """the low-pass cut-off in cycles per mm, fl32(fl32(cut) * fl32(1 / el_z)), as a double.  IPL's run transcript
    prints 'nyquist phys' = 1 / (2 el_z) (8.237717 lp/mm at 60.7 um) and 'lp_phys_freq' = 2 cut x nyquist (4.942630):
    fl32(2 * fl32(cut) * fl32(0.5 / el_z)) is the same value, the factors of two being exact."""
    return float(_fl32(float(f32(cut)) * float(_fl32(1.0 / float(f32(el_z))))))


def _axis_f2(n, el):
    """fl32(f^2) per frequency index of one axis, f = fl32(k / fl32(n * el))"""
    k = np.arange(n, dtype=np.float64)
    k[(n + 1) // 2:] -= n                                  # 0 .. n/2 - 1, -n/2 .. -1 (0 alone for n = 1)
    length = float(f32(n * float(f32(el))))
    f = _fl32(k / length)
    return _fl32(f * f)


def transfer_slab(shape, el_size_mm, z0, z1, lp_cut_off_freq=0.3, laplace_eps=0.45, hamming_amp=1.0):
    """the float32 filter factors for the z indices [z0, z1) of the padded box `shape` (z, y, x);
    el_size_mm = (x, y, z) in mm"""
    nz, ny, nx = shape
    ex, ey, ez = (float(f32(e)) for e in el_size_mm)
    sxy = _fl32(_axis_f2(nx, ex)[None, :] + _axis_f2(ny, ey)[:, None])
    f2 = _fl32(sxy[None, :, :] + _axis_f2(nz, ez)[z0:z1, None, None])
    lp = cutoff_frequency(lp_cut_off_freq, ez)
    r2 = _fl32(f2 / float(_fl32(lp * lp)))
    half = 0.5 * float(f32(hamming_amp))
    w = (1.0 - half) + half * np.cos(PI_WINDOW * np.sqrt(np.minimum(r2, 1.0)))
    s = 1.0 + _fl32(float(f32(laplace_eps)) * _fl32(f2 - 1.0))
    h = _fl32(float(f32(4.0 * np.pi ** 2)) * s * w)
    return np.where(r2 < 1.0, h, 0.0).astype(np.float32)


def laplace_hamming(volume, el_size_mm, lp_cut_off_freq=0.3, laplace_eps=0.45, hamming_amp=1.0, pad_offset="ceil",
                    slab=16):
    """IPL /fft_laplace_hamming on `volume` exactly as given ((z, y, x), any real dtype, converted to float32; no border
    is added here).  el_size_mm: the AIM header's (x, y, z) element sizes in mm, which IPL uses per axis.
    Returns the float32 filter output on the input grid.  Memory: two float32 copies of the padded box."""
    v = np.asarray(volume, np.float32)
    if v.ndim != 3:
        raise ValueError("a 3-D volume is required")
    if len(el_size_mm) != 3:
        raise ValueError("el_size_mm must hold the (x, y, z) element sizes")
    widths, inner = pad_plan(v.shape, pad_offset)
    if any(a or b for a, b in widths):
        re = np.ascontiguousarray(np.pad(v, widths, mode="reflect"))
    else:
        re = np.array(v, np.float32, order="C", copy=True)
    im = np.zeros_like(re)
    transform(re, im, -1)
    for z0 in range(0, re.shape[0], slab):
        z1 = min(z0 + slab, re.shape[0])
        h = transfer_slab(re.shape, el_size_mm, z0, z1, lp_cut_off_freq, laplace_eps, hamming_amp)
        re[z0:z1] *= h
        im[z0:z1] *= h
    transform(re, im, 1)
    del im
    re /= f32(re.size)                                     # a power of two: exact
    return np.ascontiguousarray(re[inner])


# ------------------------------------------------------------------------------------------------------ the support
def sup_support(n_with_border, blocks):
    """[start, stop) of what the commands after the threshold see along one axis of the filter box with its 1-voxel
    border, when the script has divided the image with /sup -supdim_numbers (blocks along this axis) -testoff_pixels 1.

    The kept range is the box without its border, cut to a multiple of `blocks`, centred, an odd leftover voxel dropped
    on the high side; blocks 1 keeps everything but the border.  The 2022 evaluation script runs
    '/sup -supdim_numbers 4 4 1 -testoff_pixels 1'; Script 32 has the line commented out.  The filter itself still
    sees the whole bordered box (its output then equals IPL's, and the minimum and maximum IPL prints are reproduced);
    the component labelling after the threshold sees only this range.  Evidence: on the 54 validation scans evaluated
    with the 2022 script, the number of object voxels IPL reports entering the labelling, and the mean of the
    thresholded image it prints, are reproduced by this range and by no other tried."""
    inner = int(n_with_border) - 2
    if inner < 0:
        raise ValueError("the box needs its 1-voxel border")
    b = int(blocks)
    if b < 1:
        raise ValueError("the block number must be >= 1")
    r = inner % b
    return 1 + r // 2, 1 + r // 2 + (inner - r)


def sup_box(shape_with_border, supdim=SUPDIM_2022):
    """the (z, y, x) slices of sup_support for a bordered box of shape (z, y, x); supdim in IPL's (x, y, z) order"""
    if len(supdim) != 3:
        raise ValueError("supdim must hold three block numbers (x y z)")
    bx, by, bz = (int(b) for b in supdim)
    return tuple(slice(*sup_support(n, b)) for n, b in zip(shape_with_border, (bz, by, bx)))


def apply_support(bm_with_border, supdim=SUPDIM_2022):
    """a copy of the thresholded bordered box with everything outside sup_box set to False (the border included)"""
    bm = np.asarray(bm_with_border, bool)
    out = np.zeros_like(bm)
    keep = sup_box(bm.shape, supdim)
    out[keep] = bm[keep]
    return out
