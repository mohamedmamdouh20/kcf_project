#ifndef K5_RVV_H_
#define K5_RVV_H_

#include "K5_scalar.hpp"   // K5Model, K5Work, K5_EXP_MIN

/* K5, RVV version: multi-channel Gaussian kernel correlation and complex arithmetic.
   Every function does what the ref:: function of the same name does, on the same data layout.
   All of them give the same bits as ref::, except k5_norm_rvv, which adds in another order.
   The FFT is not vectorized: it is ref::fft2 (the requirements keep it scalar). */
namespace vec
{
    /* -------- steps -------- */
    void  k5_cross_spectrum_rvv(const float *xr, const float *xi, const float *zr, const float *zi,
                                int channels, int n, float *sr, float *si);
    float k5_norm_rvv(const float *xr, const float *xi, int channels, int n);
    void  k5_gaussian_rvv(const float *c, int n, float xx, float zz, float inv_sigma2, float *k);
    void  k5_complex_multiply_rvv(const float *ar, const float *ai, const float *br, const float *bi,
                                  int n, float *rr, float *ri);
    void  k5_complex_divide_rvv(const float *yr, const float *yi, const float *kr, const float *ki,
                                float lambda, int n, float *ar, float *ai);
    void  k5_blend_rvv(float *m, const float *x, int n, float eta);

    /* -------- stages of the tracker -------- */
    void  k5_spectra_rvv(const float *features, int channels, int rows, int cols, float *xr, float *xi);
    void  k5_correlate_rvv(const float *xr, const float *xi, const float *zr, const float *zi,
                           int channels, int rows, int cols, float inv_sigma2, ref::K5Work &w);
    void  k5_train_rvv(ref::K5Model &m, const float *xr, const float *xi, bool first, ref::K5Work &w);
    void  k5_detect_rvv(const ref::K5Model &m, const float *zr, const float *zi, float *response, ref::K5Work &w);

}  // namespace vec

#endif  // K5_RVV_H_
