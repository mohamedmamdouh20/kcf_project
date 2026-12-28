#include "gtest_lite.hpp"

#include <tuple>

#include "reference_cv.hpp"
#include "kcf_test_utils.hpp"

// Expected value: the Fourier sum from its definition, in double precision.

static constexpr int MAX_N = 32 * 32;

class FftTest : public ::testing::TestWithParam<std::tuple<int, int>>
{
};

TEST_P(FftTest, ForwardMatchesDefinition)
{
    const auto [rows, cols] = GetParam();
    const int n = rows * cols;
    static float  in_re[MAX_N], in_im[MAX_N], re[MAX_N], im[MAX_N];
    static double mid_re[MAX_N], mid_im[MAX_N], cos_t[32], sin_t[32];
    FillRandom(in_re, n, -1.0f, 1.0f, 1);
    FillRandom(in_im, n, -1.0f, 1.0f, 2);
    for (int i = 0; i < n; i++) { re[i] = in_re[i]; im[i] = in_im[i]; }

    ref::fft2(re, im, rows, cols, 0);

    // rows first: mid(y, v) = sum over x of in(y, x) * exp(-2 pi i x v / cols)
    const double TWO_PI = 2.0 * 3.14159265358979323846;
    for (int k = 0; k < cols; k++) { cos_t[k] = cos(TWO_PI * k / cols); sin_t[k] = sin(TWO_PI * k / cols); }
    for (int y = 0; y < rows; y++)
        for (int v = 0; v < cols; v++)
        {
            double a = 0.0, b = 0.0;
            for (int x = 0; x < cols; x++)
            {
                const double c = cos_t[(x * v) % cols], s = sin_t[(x * v) % cols];
                a += in_re[y * cols + x] * c + in_im[y * cols + x] * s;
                b += in_im[y * cols + x] * c - in_re[y * cols + x] * s;
            }
            mid_re[y * cols + v] = a;
            mid_im[y * cols + v] = b;
        }

    // then columns
    MismatchCounter mismatches;
    for (int k = 0; k < rows; k++) { cos_t[k] = cos(TWO_PI * k / rows); sin_t[k] = sin(TWO_PI * k / rows); }
    for (int u = 0; u < rows; u++)
        for (int v = 0; v < cols; v++)
        {
            double a = 0.0, b = 0.0;
            for (int y = 0; y < rows; y++)
            {
                const double c = cos_t[(y * u) % rows], s = sin_t[(y * u) % rows];
                a += mid_re[y * cols + v] * c + mid_im[y * cols + v] * s;
                b += mid_im[y * cols + v] * c - mid_re[y * cols + v] * s;
            }
            mismatches.Check("fft re", u * cols + v, a, re[u * cols + v], 1e-4);
            mismatches.Check("fft im", u * cols + v, b, im[u * cols + v], 1e-4);
        }
    EXPECT_EQ(0, mismatches.Count());
}

TEST_P(FftTest, InverseUndoesForward)
{
    const auto [rows, cols] = GetParam();
    const int n = rows * cols;
    static float in_re[MAX_N], in_im[MAX_N], re[MAX_N], im[MAX_N];
    FillRandom(in_re, n, -1.0f, 1.0f, 3);
    FillRandom(in_im, n, -1.0f, 1.0f, 4);
    for (int i = 0; i < n; i++) { re[i] = in_re[i]; im[i] = in_im[i]; }

    ref::fft2(re, im, rows, cols, 0);
    ref::fft2(re, im, rows, cols, 1);

    MismatchCounter mismatches;
    for (int i = 0; i < n; i++)
    {
        mismatches.Check("round trip re", i, in_re[i], re[i], 2e-6);
        mismatches.Check("round trip im", i, in_im[i], im[i], 2e-6);
    }
    EXPECT_EQ(0, mismatches.Count());
}

INSTANTIATE_TEST_SUITE_P(Sizes, FftTest,
    ::testing::Combine(
        ::testing::Values(1, 2, 5, 12, 22, 32),      // powers of two, odd and mixed sizes
        ::testing::Values(1, 3, 8, 14, 22, 32)));
