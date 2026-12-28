#include "K5_scalar.hpp"
#include <cstdint>
#include "riscv_math.hpp"   // <cmath> is not available on bare metal

float ref::k5_exp(float x)
{
    if (x < K5_EXP_MIN) return 0.0f;                 /* smaller than any normal float */

    /* Range reduction: x = n * ln2 + r with |r| <= ln2 / 2, so exp(x) = 2^n * exp(r).
       ln2 is split into two parts so that n * ln2 loses no bits. */
    const float n = rintf(x * 1.44269504f);
    float r = fmaf(-n, 0.693359375f, x);
    r = fmaf(-n, -2.12194440e-4f, r);

    /* exp(r) with a polynomial in Horner form; coefficients from the Cephes library (expf). */
    float p = 1.9875691500e-4f;
    p = fmaf(p, r, 1.3981999507e-3f);
    p = fmaf(p, r, 8.3334519073e-3f);
    p = fmaf(p, r, 4.1665795894e-2f);
    p = fmaf(p, r, 1.6666665459e-1f);
    p = fmaf(p, r, 5.0000001201e-1f);
    const float exp_r = fmaf(p, r * r, r) + 1.0f;

    /* 2^n: write n into the exponent bits of a float (127 is the exponent offset). */
    union { uint32_t bits; float value; } two_n;
    two_n.bits = (uint32_t)((int32_t)n + 127) << 23;
    return exp_r * two_n.value;
}

void ref::k5_cross_spectrum(const float *xr, const float *xi, const float *zr, const float *zi,
                            int channels, int n, float *sr, float *si)
{
    for (int i = 0; i < n; i++) { sr[i] = 0.0f; si[i] = 0.0f; }

    /* Adding the channels here, before the inverse FFT, needs one inverse FFT instead of one per
       channel. The result is the same because the FFT of a sum is the sum of the FFTs. */
    for (int c = 0; c < channels; c++)
    {
        const float *ar = xr + c * n, *ai = xi + c * n;
        const float *br = zr + c * n, *bi = zi + c * n;
        for (int i = 0; i < n; i++)
        {
            sr[i] = fmaf(ai[i], bi[i], fmaf(ar[i], br[i], sr[i]));       /* + ar br + ai bi */
            si[i] = fmaf(-ai[i], br[i], fmaf(ar[i], bi[i], si[i]));      /* + ar bi - ai br */
        }
    }
}

float ref::k5_norm(const float *xr, const float *xi, int channels, int n)
{
    /* One subtotal per channel: a single running sum of all values would lose more bits. */
    float total = 0.0f;
    for (int c = 0; c < channels; c++)
    {
        float sum = 0.0f;
        for (int i = c * n; i < (c + 1) * n; i++)
            sum = fmaf(xi[i], xi[i], fmaf(xr[i], xr[i], sum));
        total += sum;
    }
    return total / (float)n;
}

void ref::k5_gaussian(const float *c, int n, float xx, float zz, float inv_sigma2, float *k)
{
    const float norms = xx + zz;
    for (int i = 0; i < n; i++)
    {
        /* squared distance ||x - z||^2 = ||x||^2 + ||z||^2 - 2 x.z; rounding can make it
           slightly negative */
        const float distance = fmaxf(fmaf(-2.0f, c[i], norms), 0.0f);
        k[i] = k5_exp(-distance * inv_sigma2);
    }
}

void ref::k5_complex_multiply(const float *ar, const float *ai, const float *br, const float *bi,
                              int n, float *rr, float *ri)
{
    for (int i = 0; i < n; i++)
    {
        /* read all four first, so the output may overwrite an input */
        const float a = ar[i], b = ai[i], p = br[i], q = bi[i];
        rr[i] = fmaf(-b, q, a * p);
        ri[i] = fmaf(b, p, a * q);
    }
}

void ref::k5_complex_divide(const float *yr, const float *yi, const float *kr, const float *ki,
                            float lambda, int n, float *ar, float *ai)
{
    for (int i = 0; i < n; i++)
    {
        /* (a + ib) / (p + iq) = (a + ib)(p - iq) / (p^2 + q^2) */
        const float a = yr[i], b = yi[i], p = kr[i] + lambda, q = ki[i];
        const float inv = 1.0f / fmaf(q, q, p * p);
        ar[i] = fmaf(b, q, a * p) * inv;
        ai[i] = fmaf(-a, q, b * p) * inv;
    }
}

void ref::k5_blend(float *m, const float *x, int n, float eta)
{
    const float keep = 1.0f - eta;
    for (int i = 0; i < n; i++) m[i] = fmaf(eta, x[i], keep * m[i]);
}

void ref::k5_make_labels(int rows, int cols, float padding, float sigma_factor, float *yr, float *yi)
{
    /* bump width in cells, relative to the target size (the patch is padding x larger) */
    const float sigma = sqrtf((float)(rows * cols)) / padding * sigma_factor;
    const float mult  = -0.5f / (sigma * sigma);
    for (int y = 0; y < rows; y++)
    {
        const int dy = (y <= rows / 2) ? y : y - rows;       /* second half = negative shifts */
        for (int x = 0; x < cols; x++)
        {
            const int dx = (x <= cols / 2) ? x : x - cols;
            yr[y * cols + x] = k5_exp(mult * (float)(dx * dx + dy * dy));
            yi[y * cols + x] = 0.0f;
        }
    }
    fft2(yr, yi, rows, cols, 0);
}

void ref::k5_spectra(const float *features, int channels, int rows, int cols, float *xr, float *xi)
{
    const int n = rows * cols;
    for (int i = 0; i < channels * n; i++) { xr[i] = features[i]; xi[i] = 0.0f; }
    for (int c = 0; c < channels; c++) fft2(xr + c * n, xi + c * n, rows, cols, 0);
}

void ref::k5_correlate_scalar(const float *xr, const float *xi, const float *zr, const float *zi,
                              int channels, int rows, int cols, float inv_sigma2, K5Work &w)
{
    const int   n  = rows * cols;
    const float xx = k5_norm(xr, xi, channels, n);
    const float zz = k5_norm(zr, zi, channels, n);

    k5_cross_spectrum(xr, xi, zr, zi, channels, n, w.tr, w.ti);
    fft2(w.tr, w.ti, rows, cols, 1);                 /* tr = dot product x.z at every shift */
    k5_gaussian(w.tr, n, xx, zz, inv_sigma2, w.kr);
    for (int i = 0; i < n; i++) w.ki[i] = 0.0f;
    fft2(w.kr, w.ki, rows, cols, 0);
}

void ref::k5_train_scalar(K5Model &m, const float *xr, const float *xi, bool first, K5Work &w)
{
    const int n = m.rows * m.cols;
    k5_correlate_scalar(xr, xi, xr, xi, m.channels, m.rows, m.cols, m.inv_sigma2, w);
    k5_complex_divide(m.yr, m.yi, w.kr, w.ki, m.lambda, n, w.tr, w.ti);

    if (first)
    {
        for (int i = 0; i < m.channels * n; i++) { m.xr[i] = xr[i]; m.xi[i] = xi[i]; }
        for (int i = 0; i < n; i++)              { m.ar[i] = w.tr[i]; m.ai[i] = w.ti[i]; }
        return;
    }
    /* The model stays in the frequency domain, so its FFTs are never recomputed. */
    k5_blend(m.xr, xr, m.channels * n, m.eta);
    k5_blend(m.xi, xi, m.channels * n, m.eta);
    k5_blend(m.ar, w.tr, n, m.eta);
    k5_blend(m.ai, w.ti, n, m.eta);
}

void ref::k5_detect_scalar(const K5Model &m, const float *zr, const float *zi, float *response, K5Work &w)
{
    const int n = m.rows * m.cols;
    k5_correlate_scalar(m.xr, m.xi, zr, zi, m.channels, m.rows, m.cols, m.inv_sigma2, w);
    k5_complex_multiply(m.ar, m.ai, w.kr, w.ki, n, w.tr, w.ti);
    fft2(w.tr, w.ti, m.rows, m.cols, 1);
    for (int i = 0; i < n; i++) response[i] = w.tr[i];
}
