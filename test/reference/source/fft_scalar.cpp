#include "fft_scalar.hpp"
#include "riscv_port.hpp"   // assert
#include "riscv_math.hpp"   // <cmath> is not available on bare metal

namespace
{
/* cos and -sin of 2 pi k / n. Kept between calls: a tracker always uses the same sizes. */
struct Twiddles
{
    int   n;
    float re[ref::FFT_MAX], im[ref::FFT_MAX];
};
Twiddles g_row_table, g_col_table;       /* one for each direction, so neither is rebuilt */

void prepare(Twiddles &t, int n)
{
    if (t.n == n) return;
    for (int k = 0; k < n; k++)
    {
        const double angle = 2.0 * 3.14159265358979323846 * k / n;
        t.re[k] = (float)cos(angle);
        t.im[k] = (float)-sin(angle);
    }
    t.n = n;
}

/* 1-D transform of n inputs that are stride apart (Cooley-Tukey, decimation in time).
   Even n: transform the even and the odd inputs separately, then combine the two halves.
   Odd n: plain DFT sum. table_step = table size / n. sign = -1 turns it into the inverse. */
void fft1(const float *in_re, const float *in_im, int stride, int n,
          float *out_re, float *out_im, const Twiddles &t, int table_step, float sign)
{
    if (n % 2 != 0)
    {
        for (int k = 0; k < n; k++)
        {
            float sum_re = 0.0f, sum_im = 0.0f;
            for (int j = 0; j < n; j++)
            {
                const int   w  = ((j * k) % n) * table_step;
                const float wr = t.re[w], wi = sign * t.im[w];
                const float a  = in_re[j * stride], b = in_im[j * stride];
                sum_re += a * wr - b * wi;
                sum_im += a * wi + b * wr;
            }
            out_re[k] = sum_re;
            out_im[k] = sum_im;
        }
        return;
    }

    const int half = n / 2;
    fft1(in_re, in_im, 2 * stride, half, out_re, out_im, t, 2 * table_step, sign);
    fft1(in_re + stride, in_im + stride, 2 * stride, half, out_re + half, out_im + half, t, 2 * table_step, sign);
    for (int k = 0; k < half; k++)
    {
        const float wr = t.re[k * table_step], wi = sign * t.im[k * table_step];
        const float a  = out_re[k + half] * wr - out_im[k + half] * wi;
        const float b  = out_re[k + half] * wi + out_im[k + half] * wr;
        out_re[k + half] = out_re[k] - a;
        out_im[k + half] = out_im[k] - b;
        out_re[k] += a;
        out_im[k] += b;
    }
}
}  // namespace

void ref::fft2(float *re, float *im, int rows, int cols, int inverse)
{
    assert(rows > 0 && rows <= FFT_MAX && cols > 0 && cols <= FFT_MAX);
    const float sign = inverse ? -1.0f : 1.0f;
    float line_re[FFT_MAX], line_im[FFT_MAX];

    prepare(g_row_table, cols);
    for (int y = 0; y < rows; y++)
    {
        float *row_re = re + y * cols, *row_im = im + y * cols;
        fft1(row_re, row_im, 1, cols, line_re, line_im, g_row_table, 1, sign);
        for (int x = 0; x < cols; x++) { row_re[x] = line_re[x]; row_im[x] = line_im[x]; }
    }

    prepare(g_col_table, rows);
    for (int x = 0; x < cols; x++)
    {
        fft1(re + x, im + x, cols, rows, line_re, line_im, g_col_table, 1, sign);
        for (int y = 0; y < rows; y++) { re[y * cols + x] = line_re[y]; im[y * cols + x] = line_im[y]; }
    }

    if (inverse)
    {
        const float scale = 1.0f / (float)(rows * cols);
        for (int i = 0; i < rows * cols; i++) { re[i] *= scale; im[i] *= scale; }
    }
}
