#include "gtest_lite.hpp"

#include <tuple>

#include "reference_cv.hpp"
#include "kcf_test_utils.hpp"
#ifdef __riscv_vector
#include "K4_rvv.hpp"
#endif

// Expected value: the textbook version in three separate steps, in double precision: normalize to
// 4 x 27 = 108 values, truncate, reduce to 31. The kernel does all of it in one pass.

static constexpr int MAX_GRID_W = 35, MAX_GRID_H = 12;
static constexpr double TOLERANCE = 2e-6;            // outputs are between 0 and about 0.85

class K4Test : public ::testing::TestWithParam<std::tuple<int, int, float>>
{
};

TEST_P(K4Test, MatchesDefinition)
{
    const auto [grid_w, grid_h, alpha] = GetParam();
    static float hist[ref::K3_BINS * MAX_GRID_W * MAX_GRID_H], hann[MAX_GRID_W * MAX_GRID_H];
    static float out[ref::K4_FEATURES * MAX_GRID_W * MAX_GRID_H], work[MAX_GRID_W * MAX_GRID_H];

    const int cells = grid_w * grid_h, out_w = grid_w - 2, out_h = grid_h - 2;
    FillRandom(hist, ref::K3_BINS * cells, 0.0f, 900.0f, 1);
    for (int i = 0; i < cells; i += 5)               // some empty cells, as in flat image areas
        for (int b = 0; b < ref::K3_BINS; b++) hist[b * cells + i] = 0.0f;
    FillRandom(hann, out_w * out_h, 0.0f, 1.0f, 2);  // any weights will do for this test

    ref::k4_normalize_hann_scalar(hist, hann, grid_w, grid_h, alpha, out, work);

    MismatchCounter mismatches;
    for (int y = 1; y <= out_h; y++)
        for (int x = 1; x <= out_w; x++)
        {
            const int out_cell = (y - 1) * out_w + (x - 1);

            double normalized[4][27];
            for (int k = 0; k < 4; k++)              // the 4 blocks of 2 x 2 cells around (x, y)
            {
                const int side_x = (k < 2) ? 1 : -1, side_y = (k % 2 == 0) ? 1 : -1;
                double energy = 0.0;
                for (int j = 0; j < 2; j++)
                    for (int i = 0; i < 2; i++)
                        for (int b = 0; b < 9; b++)
                        {
                            const double v = hist[b * cells + (y + j * side_y) * grid_w + x + i * side_x];
                            energy += v * v;
                        }
                for (int b = 0; b < 27; b++)
                {
                    const double v = hist[b * cells + y * grid_w + x] / (sqrt(energy) + 1.1920929e-7);
                    normalized[k][b] = v > alpha ? alpha : v;
                }
            }

            double expected[31] = {};
            for (int k = 0; k < 4; k++)
            {
                for (int s = 0; s < 18; s++) expected[s]      += normalized[k][9 + s] / 2.0;
                for (int u = 0; u < 9; u++)  expected[18 + u] += normalized[k][u] / 2.0;
                for (int s = 0; s < 18; s++) expected[27 + k] += normalized[k][9 + s] / sqrt(18.0);
            }
            for (int f = 0; f < 31; f++)
            {
                const int i = f * out_w * out_h + out_cell;
                mismatches.Check("features", i, expected[f] * hann[out_cell], out[i], TOLERANCE);
            }
        }
    EXPECT_EQ(0, mismatches.Count());
}

INSTANTIATE_TEST_SUITE_P(GridsAndThresholds, K4Test,
    ::testing::Combine(
        ::testing::Values(3, 4, 5, 6, 9, 19, 34, 35),    // the output is 2 cells narrower
        ::testing::Values(3, 7, 12),
        ::testing::Values(0.2f, 1000.0f)));              // the usual threshold, and no truncation

TEST(K4KnownValues, EmptyImageGivesZeros)
{
    static float hist[ref::K3_BINS * 16], hann[4] = { 1, 1, 1, 1 }, out[ref::K4_FEATURES * 4], work[16];
    ref::k4_normalize_hann_scalar(hist, hann, 4, 4, ref::K4_ALPHA, out, work);
    int wrong = 0;
    for (float v : out) if (!(v == 0.0f)) ++wrong;   // also catches NaN from 0 / 0
    EXPECT_EQ(0, wrong);
}

TEST(K4KnownValues, HannWindowShape)
{
    float hann[5 * 7];
    ref::k4_make_hann(5, 7, hann);
    EXPECT_TRUE(IsNear(0.0, hann[0], 1e-7));                 // corner
    EXPECT_TRUE(IsNear(0.0, hann[2 * 7 + 6], 1e-7));         // right edge
    EXPECT_TRUE(IsNear(1.0, hann[2 * 7 + 3], 1e-7));         // centre
    EXPECT_TRUE(IsNear(0.5, hann[1 * 7 + 3], 1e-7));         // half way down: 0.5 * 1
}

#ifdef __riscv_vector
// ---- RVV version ----
class K4RvvTest : public ::testing::TestWithParam<std::tuple<int, int, float>>
{
};

TEST_P(K4RvvTest, MatchesScalar)
{
    const auto [grid_w, grid_h, alpha] = GetParam();
    static float hist[ref::K3_BINS * MAX_GRID_W * MAX_GRID_H], hann[MAX_GRID_W * MAX_GRID_H], work[MAX_GRID_W * MAX_GRID_H];
    static float out[ref::K4_FEATURES * MAX_GRID_W * MAX_GRID_H], rvv_out[ref::K4_FEATURES * MAX_GRID_W * MAX_GRID_H];

    const int cells = grid_w * grid_h, values = ref::K4_FEATURES * (grid_w - 2) * (grid_h - 2);
    FillRandom(hist, ref::K3_BINS * cells, 0.0f, 900.0f, 6);
    for (int i = 0; i < cells; i += 5)
        for (int b = 0; b < ref::K3_BINS; b++) hist[b * cells + i] = 0.0f;
    FillRandom(hann, (grid_w - 2) * (grid_h - 2), 0.0f, 1.0f, 7);
    for (int i = 0; i < values; i++) rvv_out[i] = -1.0f;

    ref::k4_normalize_hann_scalar(hist, hann, grid_w, grid_h, alpha, out, work);
    vec::k4_normalize_hann_rvv(hist, hann, grid_w, grid_h, alpha, rvv_out, work);

    MismatchCounter mismatches;
    for (int i = 0; i < values; i++) mismatches.Check("features", i, out[i], rvv_out[i], 1e-6 * out[i]);
    EXPECT_EQ(0, mismatches.Count());
}

INSTANTIATE_TEST_SUITE_P(GridsAndThresholds, K4RvvTest,
    ::testing::Combine(
        ::testing::Values(3, 4, 9, 10, 11, 26, 35),      // the output is 2 cells narrower; vl is 8
        ::testing::Values(3, 12),
        ::testing::Values(0.2f, 1000.0f)));

TEST(K4RvvKnownValues, EmptyImageGivesZeros)
{
    static float hist[ref::K3_BINS * 16], hann[4] = { 1, 1, 1, 1 }, out[ref::K4_FEATURES * 4], work[16];
    vec::k4_normalize_hann_rvv(hist, hann, 4, 4, ref::K4_ALPHA, out, work);
    int wrong = 0;
    for (float v : out) if (!(v == 0.0f)) ++wrong;
    EXPECT_EQ(0, wrong);
}
#endif  // __riscv_vector
