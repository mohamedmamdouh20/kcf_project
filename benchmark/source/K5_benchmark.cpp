// K5: every vectorized step of the Gaussian correlation, then the whole detection stage. The
// stage also contains three FFTs, which stay scalar, so its speedup is lower than the steps'.
#include "kcf_benchmark.hpp"

static ref::KcfState state;
static float a_re[ref::KCF_MAX_N], a_im[ref::KCF_MAX_N], b_re[ref::KCF_MAX_N], b_im[ref::KCF_MAX_N];
static float blend_scalar[ref::KCF_MAX_SPECTRUM], blend_rvv[ref::KCF_MAX_SPECTRUM];

int main()
{
    EnableVectorUnit();
    PrepareTracker(state);
    const ref::K5Model &m = state.model;
    const int n = m.rows * m.cols, all = m.channels * n;
    printf("K5 benchmark: %d x %d cells, %d channels\n", m.cols, m.rows, m.channels);
    bool correct = true;

    CompareVersions("K5 cross spectrum", all,
        [&] { ref::k5_cross_spectrum(m.xr, m.xi, state.zr, state.zi, m.channels, n, a_re, a_im); },
        [&] { vec::k5_cross_spectrum_rvv(m.xr, m.xi, state.zr, state.zi, m.channels, n, b_re, b_im); });
    correct = SameOutput("cross spectrum", a_re, b_re, n, 0.0f) && correct;
    correct = SameOutput("cross spectrum (imaginary)", a_im, b_im, n, 0.0f) && correct;

    float norm_scalar = 0.0f, norm_rvv = 0.0f;
    CompareVersions("K5 norm", all,
        [&] { norm_scalar = ref::k5_norm(m.xr, m.xi, m.channels, n); },
        [&] { norm_rvv = vec::k5_norm_rvv(m.xr, m.xi, m.channels, n); });
    correct = SameOutput("norm", &norm_scalar, &norm_rvv, 1, 1e-5f * norm_scalar) && correct;

    ref::fft2(a_re, a_im, m.rows, m.cols, 1);        // now the input of the Gaussian
    static float k_scalar[ref::KCF_MAX_N], k_rvv[ref::KCF_MAX_N];
    CompareVersions("K5 Gaussian", n,
        [&] { ref::k5_gaussian(a_re, n, norm_scalar, norm_scalar, m.inv_sigma2, k_scalar); },
        [&] { vec::k5_gaussian_rvv(a_re, n, norm_scalar, norm_scalar, m.inv_sigma2, k_rvv); });
    correct = SameOutput("Gaussian", k_scalar, k_rvv, n, 0.0f) && correct;

    CompareVersions("K5 complex multiply", n,
        [&] { ref::k5_complex_multiply(m.ar, m.ai, state.kr, state.ki, n, a_re, a_im); },
        [&] { vec::k5_complex_multiply_rvv(m.ar, m.ai, state.kr, state.ki, n, b_re, b_im); });
    correct = SameOutput("multiply", a_re, b_re, n, 0.0f) && correct;
    correct = SameOutput("multiply (imaginary)", a_im, b_im, n, 0.0f) && correct;

    CompareVersions("K5 complex divide", n,
        [&] { ref::k5_complex_divide(m.yr, m.yi, state.kr, state.ki, m.lambda, n, a_re, a_im); },
        [&] { vec::k5_complex_divide_rvv(m.yr, m.yi, state.kr, state.ki, m.lambda, n, b_re, b_im); });
    correct = SameOutput("divide", a_re, b_re, n, 0.0f) && correct;
    correct = SameOutput("divide (imaginary)", a_im, b_im, n, 0.0f) && correct;

    CompareVersions("K5 blend", all,
        [&] { ref::k5_blend(blend_scalar, state.zr, all, m.eta); },
        [&] { vec::k5_blend_rvv(blend_rvv, state.zr, all, m.eta); });
    correct = SameOutput("blend", blend_scalar, blend_rvv, all, 0.0f) && correct;

    CompareVersions("K5 detect (3 scalar FFTs inside)", all,
        [&] { ref::k5_detect_scalar(m, state.zr, state.zi, a_re, state.work); },
        [&] { vec::k5_detect_rvv(m, state.zr, state.zi, b_re, state.work); });
    correct = SameOutput("response", a_re, b_re, n, 1e-4f) && correct;
    return Finish(correct);
}
