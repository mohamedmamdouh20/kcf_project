#ifndef K5_SCALAR_H_
#define K5_SCALAR_H_

#include "fft_scalar.hpp"

/* K5: correlation of the patch with the learned model.
   Method: multi-channel Gaussian (RBF) kernel correlation, element-wise complex arithmetic.

   Data layout: a feature map has C channels of N = rows * cols cells, planar (channel c starts
   at c * N). Complex numbers are split into one re and one im array. A shift of (0, 0) is at
   index 0 and negative shifts wrap around to the end, so no quadrant swap is needed. */
namespace ref
{
    typedef struct {
        int    rows, cols, channels;
        float  inv_sigma2;           /* 1 / (sigma^2 * rows * cols * channels)               */
        float  lambda;               /* regularization: avoids fitting noise                 */
        float  eta;                  /* learning rate, 0..1: share of the new frame          */
        float *xr, *xi;              /* spectrum of the learned appearance, C * N each       */
        float *ar, *ai;              /* spectrum of the learned filter alpha, N each         */
        const float *yr, *yi;        /* spectrum of the wanted response, N each              */
    } K5Model;

    typedef struct {                 /* scratch from the caller, N floats each               */
        float *kr, *ki;
        float *tr, *ti;
    } K5Work;

    /* -------- element-wise and reduction steps: the ones to vectorize -------- */

    /* exp(x) for x <= 0 without a library call. Result 0 below K5_EXP_MIN. */
    constexpr float K5_EXP_MIN = -87.33f;
    float k5_exp(float x);

    /* sum over all channels of conj(X) * Z, for every frequency (N results) */
    void  k5_cross_spectrum(const float *xr, const float *xi, const float *zr, const float *zi,
                            int channels, int n, float *sr, float *si);

    /* ||x||^2 of a feature map, from its spectrum (Parseval's theorem) */
    float k5_norm(const float *xr, const float *xi, int channels, int n);

    /* k[i] = exp(-max(xx + zz - 2 c[i], 0) * inv_sigma2); xx and zz are the two norms */
    void  k5_gaussian(const float *c, int n, float xx, float zz, float inv_sigma2, float *k);

    /* complex multiply: r = a * b */
    void  k5_complex_multiply(const float *ar, const float *ai, const float *br, const float *bi,
                              int n, float *rr, float *ri);

    /* complex divide with regularization: a = y / (k + lambda). lambda is added to the real part. */
    void  k5_complex_divide(const float *yr, const float *yi, const float *kr, const float *ki,
                            float lambda, int n, float *ar, float *ai);

    /* running average: m = (1 - eta) * m + eta * x */
    void  k5_blend(float *m, const float *x, int n, float eta);

    /* -------- stages of the tracker -------- */

    /* spectrum of the wanted response: a Gaussian bump at shift (0, 0). Called once. */
    void  k5_make_labels(int rows, int cols, float padding, float sigma_factor, float *yr, float *yi);

    /* FFT of every channel. features: K4 output, C * N. */
    void  k5_spectra(const float *features, int channels, int rows, int cols, float *xr, float *xi);

    /* What: how similar z is to x at every shift. Result: spectrum of the kernel in w.kr, w.ki. */
    void  k5_correlate_scalar(const float *xr, const float *xi, const float *zr, const float *zi,
                              int channels, int rows, int cols, float inv_sigma2, K5Work &w);

    /* What: learn from the patch spectrum x. first = true: start the model, else blend into it.
       Why:  the target's appearance changes slowly from frame to frame. */
    void  k5_train_scalar(K5Model &m, const float *xr, const float *xi, bool first, K5Work &w);

    /* What: response of the model on the patch spectrum z: N floats, highest at the target's
       shift. K6 finds that place. */
    void  k5_detect_scalar(const K5Model &m, const float *zr, const float *zi, float *response, K5Work &w);

}  // namespace ref

#endif  // K5_SCALAR_H_
