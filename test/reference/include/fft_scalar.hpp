#ifndef FFT_SCALAR_H_
#define FFT_SCALAR_H_

/* Fourier transform. Not one of the six kernels: the requirements keep it scalar. K5 needs it. */
namespace ref
{
    constexpr int FFT_MAX = 128;         /* largest number of rows or columns */

    /* 2-D FFT in place, rows * cols complex numbers in split form (re and im arrays).
       inverse = 0: forward, not scaled. inverse = 1: inverse, scaled by 1 / (rows * cols).
       Any size up to FFT_MAX works; sizes with many factors of 2 are the fastest. */
    void fft2(float *re, float *im, int rows, int cols, int inverse);

}  // namespace ref

#endif  // FFT_SCALAR_H_
