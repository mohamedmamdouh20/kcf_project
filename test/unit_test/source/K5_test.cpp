#include "gtest_lite.hpp"

#include <tuple>

#include "reference_cv.hpp"
#include "kcf_test_utils.hpp"

// Expected value: every step in double precision. The whole correlation is compared with its
// definition without any FFT: shift z, subtract, square, sum, exp.

static constexpr int MAX_LEN = 129;

// exp(x) = exp(x / 1024)^1024, with a short Taylor series for the small argument.
static double ExactExp(double x)
{
    const double r = x / 1024.0;
    double y = 1.0;
    for (int k = 10; k >= 1; k--) y = 1.0 + r / k * y;
    for (int i = 0; i < 10; i++) y *= y;
    return y;
}

class K5StepTest : public ::testing::TestWithParam<int>
{
};

TEST_P(K5StepTest, ComplexArithmeticMatchesDefinition)
{
    const int n = GetParam();
    static float ar[MAX_LEN], ai[MAX_LEN], br[MAX_LEN], bi[MAX_LEN], rr[MAX_LEN], ri[MAX_LEN];
    FillRandom(ar, n, -2.0f, 2.0f, 1);
    FillRandom(ai, n, -2.0f, 2.0f, 2);
    FillRandom(br, n, 0.5f, 3.0f, 3);
    FillRandom(bi, n, -2.0f, 2.0f, 4);
    MismatchCounter mismatches;

    ref::k5_complex_multiply(ar, ai, br, bi, n, rr, ri);
    for (int i = 0; i < n; i++)
    {
        mismatches.Check("multiply re", i, (double)ar[i] * br[i] - (double)ai[i] * bi[i], rr[i], 2e-6);
        mismatches.Check("multiply im", i, (double)ar[i] * bi[i] + (double)ai[i] * br[i], ri[i], 2e-6);
    }

    const float lambda = 0.25f;
    ref::k5_complex_divide(ar, ai, br, bi, lambda, n, rr, ri);
    for (int i = 0; i < n; i++)                      // (a / b) * b must give a back
    {
        const double p = (double)br[i] + lambda, q = bi[i];
        mismatches.Check("divide re", i, ar[i], rr[i] * p - ri[i] * q, 3e-6);
        mismatches.Check("divide im", i, ai[i], rr[i] * q + ri[i] * p, 3e-6);
    }
    EXPECT_EQ(0, mismatches.Count());
}

TEST_P(K5StepTest, SumsMatchDefinition)
{
    const int n = GetParam(), channels = 3;
    static float xr[3 * MAX_LEN], xi[3 * MAX_LEN], zr[3 * MAX_LEN], zi[3 * MAX_LEN];
    static float sr[MAX_LEN], si[MAX_LEN];
    FillRandom(xr, channels * n, -1.0f, 1.0f, 1);
    FillRandom(xi, channels * n, -1.0f, 1.0f, 2);
    FillRandom(zr, channels * n, -1.0f, 1.0f, 3);
    FillRandom(zi, channels * n, -1.0f, 1.0f, 4);

    ref::k5_cross_spectrum(xr, xi, zr, zi, channels, n, sr, si);
    MismatchCounter mismatches;
    double sum_sq = 0.0;
    for (int i = 0; i < n; i++)
    {
        double re = 0.0, im = 0.0;
        for (int c = 0; c < channels; c++)
        {
            const double a = xr[c * n + i], b = xi[c * n + i], p = zr[c * n + i], q = zi[c * n + i];
            re += a * p + b * q;                     // conj(a + ib) * (p + iq)
            im += a * q - b * p;
            sum_sq += a * a + b * b;
        }
        mismatches.Check("cross spectrum re", i, re, sr[i], 1e-6);
        mismatches.Check("cross spectrum im", i, im, si[i], 1e-6);
    }
    mismatches.Check("norm", 0, sum_sq / n, ref::k5_norm(xr, xi, channels, n), 1e-5);
    EXPECT_EQ(0, mismatches.Count());
}

TEST_P(K5StepTest, GaussianAndBlendMatchDefinition)
{
    const int n = GetParam();
    static float c[MAX_LEN], k[MAX_LEN], m[MAX_LEN], old[MAX_LEN];
    FillRandom(c, n, -5.0f, 7.0f, 1);                // above 6 the distance would be negative
    ref::k5_gaussian(c, n, 5.0f, 7.0f, 0.75f, k);
    MismatchCounter mismatches;
    for (int i = 0; i < n; i++)
    {
        const double distance = 12.0 - 2.0 * c[i];
        mismatches.Check("gaussian", i, ExactExp(distance > 0 ? -0.75 * distance : 0.0), k[i], 1e-6);
    }

    FillRandom(m, n, -1.0f, 1.0f, 2);
    for (int i = 0; i < n; i++) old[i] = m[i];
    ref::k5_blend(m, c, n, 0.02f);
    for (int i = 0; i < n; i++)
        mismatches.Check("blend", i, 0.98 * old[i] + 0.02 * c[i], m[i], 1e-6);
    EXPECT_EQ(0, mismatches.Count());
}

INSTANTIATE_TEST_SUITE_P(Lengths, K5StepTest,
    ::testing::Values(1, 3, 4, 7, 16, 31, 32, 33, 129));

TEST(K5KnownValues, ExpIsAccurateOverItsRange)
{
    MismatchCounter mismatches;
    for (int i = 0; i <= 870; i++)                   // 0, -0.1, ... -87
    {
        const float  x        = -0.1f * (float)i;
        const double expected = ExactExp(x);
        mismatches.Check("exp (ratio)", i, 1.0, ref::k5_exp(x) / expected, 5e-7);
    }
    EXPECT_EQ(0, mismatches.Count());
    EXPECT_TRUE(ref::k5_exp(0.0f) == 1.0f);
    EXPECT_TRUE(ref::k5_exp(-100.0f) == 0.0f);
}

// ---- the stages together, on feature maps ----

static constexpr int CHANNELS = 5, MAX_CELLS = 16 * 16;
static float x_map[CHANNELS * MAX_CELLS], z_map[CHANNELS * MAX_CELLS];
static float xr[CHANNELS * MAX_CELLS], xi[CHANNELS * MAX_CELLS];
static float zr[CHANNELS * MAX_CELLS], zi[CHANNELS * MAX_CELLS];
static float model_xr[CHANNELS * MAX_CELLS], model_xi[CHANNELS * MAX_CELLS];
static float model_ar[MAX_CELLS], model_ai[MAX_CELLS], yr[MAX_CELLS], yi[MAX_CELLS];
static float work_kr[MAX_CELLS], work_ki[MAX_CELLS], work_tr[MAX_CELLS], work_ti[MAX_CELLS];
static float response[MAX_CELLS];
static ref::K5Work work = { work_kr, work_ki, work_tr, work_ti };

static constexpr float PADDING = 2.5f, OUTPUT_SIGMA = 0.125f, SIGMA = 0.6f, LAMBDA = 1e-4f;

static ref::K5Model MakeModel(int rows, int cols, float eta)
{
    ref::k5_make_labels(rows, cols, PADDING, OUTPUT_SIGMA, yr, yi);
    return { rows, cols, CHANNELS, 1.0f / (SIGMA * SIGMA * (float)(rows * cols * CHANNELS)), LAMBDA, eta,
             model_xr, model_xi, model_ar, model_ai, yr, yi };
}

class K5StageTest : public ::testing::TestWithParam<std::tuple<int, int>>
{
};

TEST_P(K5StageTest, CorrelationMatchesDefinition)
{
    const auto [rows, cols] = GetParam();
    const int n = rows * cols;
    const double inv_sigma2 = 1.0 / (0.36 * n * CHANNELS);
    FillRandom(x_map, CHANNELS * n, 0.0f, 1.0f, 1);
    FillRandom(z_map, CHANNELS * n, 0.0f, 1.0f, 2);
    ref::k5_spectra(x_map, CHANNELS, rows, cols, xr, xi);
    ref::k5_spectra(z_map, CHANNELS, rows, cols, zr, zi);

    ref::k5_correlate_scalar(xr, xi, zr, zi, CHANNELS, rows, cols, (float)inv_sigma2, work);
    ref::fft2(work.kr, work.ki, rows, cols, 1);      // back to one kernel value per shift

    MismatchCounter mismatches;
    for (int sy = 0; sy < rows; sy++)
        for (int sx = 0; sx < cols; sx++)
        {
            double distance = 0.0;                   // between x and z moved back by (sy, sx)
            for (int c = 0; c < CHANNELS; c++)
                for (int y = 0; y < rows; y++)
                    for (int x = 0; x < cols; x++)
                    {
                        const double d = (double)x_map[(c * rows + y) * cols + x]
                                       - z_map[(c * rows + (y + sy) % rows) * cols + (x + sx) % cols];
                        distance += d * d;
                    }
            mismatches.Check("kernel", sy * cols + sx, ExactExp(-distance * inv_sigma2),
                             work.kr[sy * cols + sx], 5e-6);
        }
    EXPECT_EQ(0, mismatches.Count());
}

// Learn a patch, move it by a known shift, and check that detection reports that shift.
TEST_P(K5StageTest, DetectionFindsKnownShift)
{
    const auto [rows, cols] = GetParam();
    const int n = rows * cols;
    const int shift_y = rows / 4, shift_x = -(cols / 3);
    ref::K5Model model = MakeModel(rows, cols, 0.012f);
    FillRandom(x_map, CHANNELS * n, 0.0f, 1.0f, 5);
    for (int c = 0; c < CHANNELS; c++)
        for (int y = 0; y < rows; y++)
            for (int x = 0; x < cols; x++)
                z_map[(c * rows + (y + shift_y) % rows) * cols + (x + shift_x + cols) % cols] =
                    x_map[(c * rows + y) * cols + x];
    ref::k5_spectra(x_map, CHANNELS, rows, cols, xr, xi);
    ref::k5_spectra(z_map, CHANNELS, rows, cols, zr, zi);

    ref::k5_train_scalar(model, xr, xi, true, work);
    ref::k5_detect_scalar(model, zr, zi, response, work);

    const ref::K6Peak peak = ref::k6_peak_scalar(response, rows, cols);
    EXPECT_TRUE(IsNear(shift_x, peak.dx, 0.01));
    EXPECT_TRUE(IsNear(shift_y, peak.dy, 0.01));
    EXPECT_TRUE(IsNear(1.0, peak.value, 0.01));      // the labels have a peak of 1
}

TEST_P(K5StageTest, SecondTrainingBlendsIntoModel)
{
    const auto [rows, cols] = GetParam();
    const int n = rows * cols;
    static float first_ar[MAX_CELLS], first_ai[MAX_CELLS];
    const float eta = 0.25f;
    ref::K5Model model = MakeModel(rows, cols, eta);
    FillRandom(x_map, CHANNELS * n, 0.0f, 1.0f, 6);
    FillRandom(z_map, CHANNELS * n, 0.0f, 1.0f, 7);
    ref::k5_spectra(x_map, CHANNELS, rows, cols, xr, xi);
    ref::k5_spectra(z_map, CHANNELS, rows, cols, zr, zi);

    ref::k5_train_scalar(model, xr, xi, true, work);
    for (int i = 0; i < n; i++) { first_ar[i] = model.ar[i]; first_ai[i] = model.ai[i]; }
    ref::k5_train_scalar(model, zr, zi, false, work);   // leaves the second frame's alpha in work

    MismatchCounter mismatches;
    for (int i = 0; i < CHANNELS * n; i++)
    {
        mismatches.Check("model x re", i, 0.75 * xr[i] + 0.25 * zr[i], model.xr[i], 1e-4);
        mismatches.Check("model x im", i, 0.75 * xi[i] + 0.25 * zi[i], model.xi[i], 1e-4);
    }
    for (int i = 0; i < n; i++)
    {
        const double re = 0.75 * first_ar[i] + 0.25 * work.tr[i], im = 0.75 * first_ai[i] + 0.25 * work.ti[i];
        const double tolerance = 1e-6 * (1.0 + sqrt(re * re + im * im));
        mismatches.Check("model alpha re", i, re, model.ar[i], tolerance);
        mismatches.Check("model alpha im", i, im, model.ai[i], tolerance);
    }
    EXPECT_EQ(0, mismatches.Count());
}

INSTANTIATE_TEST_SUITE_P(Grids, K5StageTest,
    ::testing::Combine(::testing::Values(8, 11, 16), ::testing::Values(9, 14, 16)));
