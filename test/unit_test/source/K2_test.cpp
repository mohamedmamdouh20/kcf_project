#include "gtest_lite.hpp"

#include <tuple>

#include "reference_cv.hpp"
#include "kcf_test_utils.hpp"
#ifdef __riscv_vector
#include "K2_rvv.hpp"
#endif

// Expected value: the gradient recomputed in double precision. The bin is checked by what it
// means: the angle between the gradient and the direction bin * 20 degrees is at most 10 degrees.

static constexpr int MAX_W = 67, MAX_H = 23, MAX_CHANNELS = 3;
static constexpr double DEGREE = 3.14159265358979323846 / 180.0;

class K2Test : public ::testing::TestWithParam<std::tuple<int, int, int>>
{
};

TEST_P(K2Test, MatchesDefinition)
{
    const auto [w, h, channels] = GetParam();
    static float   in[MAX_CHANNELS * MAX_W * MAX_H], mag[MAX_W * MAX_H];
    static uint8_t bin[MAX_W * MAX_H];

    RandomInt<int> random(0, 255);
    for (int i = 0; i < channels * w * h; i++) in[i] = (float)random.get();

    ref::k2_gradient_scalar(in, w, h, channels, mag, bin);

    MismatchCounter mismatches;
    int wrong_bins = 0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
        {
            const int i = y * w + x;
            if (x == 0 || y == 0 || x == w - 1 || y == h - 1)
            {
                mismatches.Check("border magnitude", i, 0.0, mag[i], 0.0);
                if (bin[i] != 0) ++wrong_bins;
                continue;
            }

            double length = -1.0, gx = 0.0, gy = 0.0;        // strongest channel
            for (int c = 0; c < channels; c++)
            {
                const float *p = in + c * w * h;
                const double cx = (double)p[i + 1] - p[i - 1], cy = (double)p[i + w] - p[i - w];
                const double l  = sqrt(cx * cx + cy * cy);
                if (l > length) { length = l; gx = cx; gy = cy; }
            }
            mismatches.Check("magnitude", i, length, mag[i], 1e-6 * length);

            const double angle = bin[i] * 20 * DEGREE;
            const double along = gx * cos(angle) + gy * sin(angle);
            if (bin[i] >= 18 || along < length * cos(10 * DEGREE) - 1e-4) ++wrong_bins;
        }
    EXPECT_EQ(0, mismatches.Count());
    EXPECT_EQ(0, wrong_bins);
}

INSTANTIATE_TEST_SUITE_P(Sizes, K2Test,
    ::testing::Combine(
        ::testing::Values(1, 2, 3, 6, 7, 18, 33, 67),   // width - 2 pixels are computed per row
        ::testing::Values(1, 3, 10, 23),
        ::testing::Values(1, 3)));

TEST(K2KnownValues, BinOfKnownDirections)
{
    for (int b = 0; b < ref::K2_SIGNED_BINS; b++)       // the exact middle of every bin
        EXPECT_EQ(b, ref::k2_orientation_bin((float)(50.0 * cos(b * 20 * DEGREE)),
                                             (float)(50.0 * sin(b * 20 * DEGREE))));
    EXPECT_EQ(0, ref::k2_orientation_bin(0.0f, 0.0f));  // no edge at all
}

TEST(K2KnownValues, RampHasConstantGradient)
{
    float in[5 * 5], mag[5 * 5];
    uint8_t bin[5 * 5];
    for (int i = 0; i < 25; i++) in[i] = 3.0f * (float)(i % 5) ;   // +3 per pixel to the right
    ref::k2_gradient_scalar(in, 5, 5, 1, mag, bin);
    EXPECT_TRUE(mag[2 * 5 + 2] == 6.0f);
    EXPECT_EQ(0, (int)bin[2 * 5 + 2]);
}

#ifdef __riscv_vector
// ---- RVV version: the same bits as the scalar one ----
class K2RvvTest : public ::testing::TestWithParam<std::tuple<int, int, int>>
{
};

TEST_P(K2RvvTest, MatchesScalar)
{
    const auto [w, h, channels] = GetParam();
    static float   in[MAX_CHANNELS * MAX_W * MAX_H], mag[MAX_W * MAX_H], rvv_mag[MAX_W * MAX_H];
    static uint8_t bin[MAX_W * MAX_H], rvv_bin[MAX_W * MAX_H];

    for (const float step : { 0.0f, 60.0f, 1.0f })   // fractions; few levels: many ties and flat areas; whole levels
    {
        FillRandom(in, channels * w * h, 0.0f, 255.0f, 3);
        if (step > 0.0f)
            for (int i = 0; i < channels * w * h; i++) in[i] = step * (float)(int)(in[i] / step);
        for (int i = 0; i < w * h; i++) { rvv_mag[i] = -1.0f; rvv_bin[i] = 99; }

        ref::k2_gradient_scalar(in, w, h, channels, mag, bin);
        vec::k2_gradient_rvv(in, w, h, channels, rvv_mag, rvv_bin);

        MismatchCounter mismatches;
        for (int i = 0; i < w * h; i++)
        {
            mismatches.Check("magnitude", i, mag[i], rvv_mag[i], 0.0);
            mismatches.Check("bin", i, bin[i], rvv_bin[i], 0.0);
        }
        EXPECT_EQ(0, mismatches.Count());
    }
}

INSTANTIATE_TEST_SUITE_P(Sizes, K2RvvTest,
    ::testing::Combine(
        ::testing::Values(1, 2, 3, 6, 17, 18, 19, 67),   // width - 2 pixels are computed per row
        ::testing::Values(1, 2, 10),
        ::testing::Values(1, 3)));

TEST(K2RvvKnownValues, MiddleOfEveryBin)
{
    for (int b = 0; b < ref::K2_SIGNED_BINS; b++)
    {
        float in[9] = {}, mag[9];
        uint8_t bin[9];
        in[5] = (float)(50.0 * cos(b * 20 * DEGREE));    // right neighbour of the middle pixel
        in[7] = (float)(50.0 * sin(b * 20 * DEGREE));    // lower neighbour
        vec::k2_gradient_rvv(in, 3, 3, 1, mag, bin);
        EXPECT_EQ(b, (int)bin[4]);
    }
}
#endif  // __riscv_vector
