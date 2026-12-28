#include "K5_rvv.hpp"
#include <cstddef>
#include <riscv_vector.h>
#include "rvv_loop.hpp"

/* How to read the loops: vec::for_each_m4(n, ...) (rvv_loop.hpp) goes through n floats, vl at a time.
   m4 = 4 registers work together: vl is 16 with 128-bit registers, and less in the last round.
   m8 (32 floats) is used where few values are alive at once, m4 where 8 groups are needed.

   vfmacc and vfnmsac multiply and add with one rounding, like fmaf in the scalar version. */

namespace
{
void copy(float *to, const float *from, int n)
{
    vec::for_each_m8(n, [&](int i, size_t vl) RVV_BODY
    {
        __riscv_vse32_v_f32m8(to + i, __riscv_vle32_v_f32m8(from + i, vl), vl);
    });
}

void set_zero(float *to, int n)
{
    vec::for_each_m8(n, [&](int i, size_t vl) RVV_BODY
    {
        __riscv_vse32_v_f32m8(to + i, __riscv_vfmv_v_f_f32m8(0.0f, vl), vl);
    });
}

/* exp(x) for vl values at once: the same steps and constants as ref::k5_exp. */
inline vfloat32m4_t exp_vector(vfloat32m4_t x, size_t vl)
{
    const vbool8_t too_small = __riscv_vmflt_vf_f32m4_b8(x, ref::K5_EXP_MIN, vl);

    /* x = n * ln2 + r. The conversion to integer rounds to nearest, like rintf. */
    const vint32m4_t   n  = __riscv_vfcvt_x_f_v_i32m4(__riscv_vfmul_vf_f32m4(x, 1.44269504f, vl), vl);
    const vfloat32m4_t nf = __riscv_vfcvt_f_x_v_f32m4(n, vl);
    vfloat32m4_t r = __riscv_vfnmsac_vf_f32m4(x, 0.693359375f, nf, vl);
    r = __riscv_vfnmsac_vf_f32m4(r, -2.12194440e-4f, nf, vl);

    /* polynomial in Horner form: p = p * r + next coefficient */
    vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.9875691500e-4f, vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.3981999507e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(8.3334519073e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(4.1665795894e-2f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.6666665459e-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(5.0000001201e-1f, vl), vl);
    const vfloat32m4_t r2 = __riscv_vfmul_vv_f32m4(r, r, vl);
    const vfloat32m4_t exp_r = __riscv_vfadd_vf_f32m4(__riscv_vfmacc_vv_f32m4(r, p, r2, vl), 1.0f, vl);

    /* 2^n: write n into the exponent bits (127 is the exponent offset) */
    const vint32m4_t   bits  = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(n, 127, vl), 23, vl);
    const vfloat32m4_t two_n = __riscv_vreinterpret_v_i32m4_f32m4(bits);

    /* no branch per element: compute all, then replace the too small ones by 0 */
    return __riscv_vfmerge_vfm_f32m4(__riscv_vfmul_vv_f32m4(exp_r, two_n, vl), 0.0f, too_small, vl);
}
}  // namespace

void vec::k5_cross_spectrum_rvv(const float *xr, const float *xi, const float *zr, const float *zi,
                                int channels, int n, float *sr, float *si)
{
    /* Loop order: vl frequencies, then all channels for them. The sums stay in registers and are
       stored once, while the scalar loop loads and stores them for every channel. */
    vec::for_each_m4(n, [&](int i, size_t vl) RVV_BODY
    {
        vfloat32m4_t re = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vfloat32m4_t im = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        for (int c = 0; c < channels; c++)
        {
            const ptrdiff_t at = (ptrdiff_t)c * n + i;
            const vfloat32m4_t a = __riscv_vle32_v_f32m4(xr + at, vl);
            const vfloat32m4_t b = __riscv_vle32_v_f32m4(xi + at, vl);
            const vfloat32m4_t p = __riscv_vle32_v_f32m4(zr + at, vl);
            const vfloat32m4_t q = __riscv_vle32_v_f32m4(zi + at, vl);
            re = __riscv_vfmacc_vv_f32m4(re, a, p, vl);      /* conj(a + ib) * (p + iq) */
            re = __riscv_vfmacc_vv_f32m4(re, b, q, vl);
            im = __riscv_vfmacc_vv_f32m4(im, a, q, vl);
            im = __riscv_vfnmsac_vv_f32m4(im, b, p, vl);
        }
        __riscv_vse32_v_f32m4(sr + i, re, vl);
        __riscv_vse32_v_f32m4(si + i, im, vl);
    });
}

float vec::k5_norm_rvv(const float *xr, const float *xi, int channels, int n)
{
    /* One running sum per lane (vector element), added together at the end. That is another order
       than in the scalar version, so the last bits can differ.
       The lanes are added by scalar code. RVV has an instruction for it (vfredusum), but the
       version that used it, with a tail-undisturbed last round, was right on QEMU and wrong on our
       XiangShan gem5. It runs once per norm, so little time is lost. */
    constexpr int MAX_LANES = 256;                               /* registers up to 1024 bits */
    const int    total = channels * n;
    const size_t lanes = __riscv_vsetvl_e32m8(MAX_LANES);
    float        part[MAX_LANES];

    vfloat32m8_t sums = __riscv_vfmv_v_f_f32m8(0.0f, lanes);
    int i = 0;
    for (; i + (int)lanes <= total; i += (int)lanes)
    {
        const vfloat32m8_t re = __riscv_vle32_v_f32m8(xr + i, lanes);
        const vfloat32m8_t im = __riscv_vle32_v_f32m8(xi + i, lanes);
        sums = __riscv_vfmacc_vv_f32m8(sums, re, re, lanes);
        sums = __riscv_vfmacc_vv_f32m8(sums, im, im, lanes);
    }
    __riscv_vse32_v_f32m8(part, sums, lanes);

    float sum = 0.0f;
    for (int lane = 0; lane < (int)lanes; lane++) sum += part[lane];
    for (; i < total; i++) sum += xr[i] * xr[i] + xi[i] * xi[i];  /* the rest, less than one vector */
    return sum / (float)n;
}

void vec::k5_gaussian_rvv(const float *c, int n, float xx, float zz, float inv_sigma2, float *k)
{
    const float norms = xx + zz;
    vec::for_each_m4(n, [&](int i, size_t vl) RVV_BODY
    {
        vfloat32m4_t distance = __riscv_vfmv_v_f_f32m4(norms, vl);
        distance = __riscv_vfmacc_vf_f32m4(distance, -2.0f, __riscv_vle32_v_f32m4(c + i, vl), vl);
        distance = __riscv_vfmax_vf_f32m4(distance, 0.0f, vl);
        const vfloat32m4_t x = __riscv_vfmul_vf_f32m4(distance, -inv_sigma2, vl);
        __riscv_vse32_v_f32m4(k + i, exp_vector(x, vl), vl);
    });
}

void vec::k5_complex_multiply_rvv(const float *ar, const float *ai, const float *br, const float *bi,
                                  int n, float *rr, float *ri)
{
    vec::for_each_m4(n, [&](int i, size_t vl) RVV_BODY
    {
        const vfloat32m4_t a = __riscv_vle32_v_f32m4(ar + i, vl);
        const vfloat32m4_t b = __riscv_vle32_v_f32m4(ai + i, vl);
        const vfloat32m4_t p = __riscv_vle32_v_f32m4(br + i, vl);
        const vfloat32m4_t q = __riscv_vle32_v_f32m4(bi + i, vl);
        const vfloat32m4_t re = __riscv_vfnmsac_vv_f32m4(__riscv_vfmul_vv_f32m4(a, p, vl), b, q, vl);
        const vfloat32m4_t im = __riscv_vfmacc_vv_f32m4(__riscv_vfmul_vv_f32m4(a, q, vl), b, p, vl);
        __riscv_vse32_v_f32m4(rr + i, re, vl);
        __riscv_vse32_v_f32m4(ri + i, im, vl);
    });
}

void vec::k5_complex_divide_rvv(const float *yr, const float *yi, const float *kr, const float *ki,
                                float lambda, int n, float *ar, float *ai)
{
    vec::for_each_m4(n, [&](int i, size_t vl) RVV_BODY
    {
        const vfloat32m4_t p = __riscv_vfadd_vf_f32m4(__riscv_vle32_v_f32m4(kr + i, vl), lambda, vl);
        const vfloat32m4_t q = __riscv_vle32_v_f32m4(ki + i, vl);

        /* one division per element instead of two: 1 / (p^2 + q^2), then multiply */
        const vfloat32m4_t size = __riscv_vfmacc_vv_f32m4(__riscv_vfmul_vv_f32m4(p, p, vl), q, q, vl);
        const vfloat32m4_t inv  = __riscv_vfrdiv_vf_f32m4(size, 1.0f, vl);

        const vfloat32m4_t a = __riscv_vle32_v_f32m4(yr + i, vl);
        const vfloat32m4_t b = __riscv_vle32_v_f32m4(yi + i, vl);
        const vfloat32m4_t re = __riscv_vfmacc_vv_f32m4(__riscv_vfmul_vv_f32m4(a, p, vl), b, q, vl);
        const vfloat32m4_t im = __riscv_vfnmsac_vv_f32m4(__riscv_vfmul_vv_f32m4(b, p, vl), a, q, vl);
        __riscv_vse32_v_f32m4(ar + i, __riscv_vfmul_vv_f32m4(re, inv, vl), vl);
        __riscv_vse32_v_f32m4(ai + i, __riscv_vfmul_vv_f32m4(im, inv, vl), vl);
    });
}

void vec::k5_blend_rvv(float *m, const float *x, int n, float eta)
{
    const float  keep = 1.0f - eta;
    const size_t full = __riscv_vsetvlmax_e32m4();
    const int    step = 2 * (int)full;

    /* Two independent groups per round: while one waits for its loads, the other can work. */
    int i = 0;
    for (; i + step <= n; i += step)
    {
        float       *m1 = m + i + full;
        const float *x1 = x + i + full;
        vfloat32m4_t a = __riscv_vle32_v_f32m4(m + i, full);
        vfloat32m4_t b = __riscv_vle32_v_f32m4(m1, full);
        const vfloat32m4_t p = __riscv_vle32_v_f32m4(x + i, full);
        const vfloat32m4_t q = __riscv_vle32_v_f32m4(x1, full);
        a = __riscv_vfmul_vf_f32m4(a, keep, full);
        b = __riscv_vfmul_vf_f32m4(b, keep, full);
        a = __riscv_vfmacc_vf_f32m4(a, eta, p, full);
        b = __riscv_vfmacc_vf_f32m4(b, eta, q, full);
        __riscv_vse32_v_f32m4(m + i, a, full);
        __riscv_vse32_v_f32m4(m1, b, full);
    }
    vec::for_each_m4(n - i, [&](int j, size_t vl) RVV_BODY
    {
        const vfloat32m4_t old = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(m + i + j, vl), keep, vl);
        const vfloat32m4_t now = __riscv_vle32_v_f32m4(x + i + j, vl);
        __riscv_vse32_v_f32m4(m + i + j, __riscv_vfmacc_vf_f32m4(old, eta, now, vl), vl);
    });
}

/* The stages follow the ref:: ones step by step; ref::fft2 is the scalar FFT. */

void vec::k5_spectra_rvv(const float *features, int channels, int rows, int cols, float *xr, float *xi)
{
    const int n = rows * cols;
    copy(xr, features, channels * n);
    set_zero(xi, channels * n);
    for (int c = 0; c < channels; c++) ref::fft2(xr + c * n, xi + c * n, rows, cols, 0);
}

void vec::k5_correlate_rvv(const float *xr, const float *xi, const float *zr, const float *zi,
                           int channels, int rows, int cols, float inv_sigma2, ref::K5Work &w)
{
    const int   n  = rows * cols;
    const float xx = k5_norm_rvv(xr, xi, channels, n);
    const float zz = k5_norm_rvv(zr, zi, channels, n);

    k5_cross_spectrum_rvv(xr, xi, zr, zi, channels, n, w.tr, w.ti);
    ref::fft2(w.tr, w.ti, rows, cols, 1);
    k5_gaussian_rvv(w.tr, n, xx, zz, inv_sigma2, w.kr);
    set_zero(w.ki, n);
    ref::fft2(w.kr, w.ki, rows, cols, 0);
}

void vec::k5_train_rvv(ref::K5Model &m, const float *xr, const float *xi, bool first, ref::K5Work &w)
{
    const int n = m.rows * m.cols;
    k5_correlate_rvv(xr, xi, xr, xi, m.channels, m.rows, m.cols, m.inv_sigma2, w);
    k5_complex_divide_rvv(m.yr, m.yi, w.kr, w.ki, m.lambda, n, w.tr, w.ti);

    if (first)
    {
        copy(m.xr, xr, m.channels * n);
        copy(m.xi, xi, m.channels * n);
        copy(m.ar, w.tr, n);
        copy(m.ai, w.ti, n);
        return;
    }
    k5_blend_rvv(m.xr, xr, m.channels * n, m.eta);
    k5_blend_rvv(m.xi, xi, m.channels * n, m.eta);
    k5_blend_rvv(m.ar, w.tr, n, m.eta);
    k5_blend_rvv(m.ai, w.ti, n, m.eta);
}

void vec::k5_detect_rvv(const ref::K5Model &m, const float *zr, const float *zi, float *response, ref::K5Work &w)
{
    const int n = m.rows * m.cols;
    k5_correlate_rvv(m.xr, m.xi, zr, zi, m.channels, m.rows, m.cols, m.inv_sigma2, w);
    k5_complex_multiply_rvv(m.ar, m.ai, w.kr, w.ki, n, w.tr, w.ti);
    ref::fft2(w.tr, w.ti, m.rows, m.cols, 1);
    copy(response, w.tr, n);
}
