#include "gtest_lite.hpp"

#include <tuple>

#include "reference_cv.hpp"
#include "kcf_test_utils.hpp"

// Expected value: known in advance. The response map is built from a parabola whose top is put at
// a chosen place between two cells, so the right answer is that place.

static constexpr int MAX_ROWS = 23, MAX_COLS = 35;
static constexpr float TOP_X = 0.25f, TOP_Y = -0.375f;     // top, relative to the highest cell
static float response[MAX_ROWS * MAX_COLS];

static int CyclicDistance(int from, int to, int n)         // -n/2 .. n/2, the map wraps around
{
    int d = to - from;
    if (d > n / 2)  d -= n;
    if (d < -(n / 2)) d += n;
    return d;
}

class K6Test : public ::testing::TestWithParam<std::tuple<int, int>>
{
};

TEST_P(K6Test, FindsPeakAtEveryPosition)
{
    const auto [rows, cols] = GetParam();
    MismatchCounter mismatches;
    for (int peak_y = 0; peak_y < rows; peak_y++)
        for (int peak_x = 0; peak_x < cols; peak_x++)
        {
            for (int y = 0; y < rows; y++)
                for (int x = 0; x < cols; x++)
                {
                    const float dx = (float)CyclicDistance(peak_x, x, cols) - TOP_X;
                    const float dy = (float)CyclicDistance(peak_y, y, rows) - TOP_Y;
                    response[y * cols + x] = 1.0f - dx * dx - dy * dy;
                }

            const ref::K6Peak peak = ref::k6_peak_scalar(response, rows, cols);
            const int index = peak_y * cols + peak_x;
            mismatches.Check("dx", index, CyclicDistance(0, peak_x, cols) + TOP_X, peak.dx, 1e-5);
            mismatches.Check("dy", index, CyclicDistance(0, peak_y, rows) + TOP_Y, peak.dy, 1e-5);
            mismatches.Check("value", index, response[index], peak.value, 0.0);
        }
    EXPECT_EQ(0, mismatches.Count());
}

INSTANTIATE_TEST_SUITE_P(Sizes, K6Test,
    ::testing::Combine(::testing::Values(3, 4, 8, 23), ::testing::Values(3, 5, 8, 16, 35)));

TEST(K6KnownValues, FirstOfEqualMaximaWins)
{
    for (int i = 0; i < 8 * 8; i++) response[i] = 0.0f;
    response[1 * 8 + 2] = response[1 * 8 + 6] = response[5 * 8 + 1] = 1.0f;
    const ref::K6Peak peak = ref::k6_peak_scalar(response, 8, 8);
    EXPECT_TRUE(peak.dx == 2.0f);
    EXPECT_TRUE(peak.dy == 1.0f);
}

TEST(K6KnownValues, FlatMapMeansNoMotion)
{
    for (int i = 0; i < 8 * 8; i++) response[i] = 0.5f;
    const ref::K6Peak peak = ref::k6_peak_scalar(response, 8, 8);
    EXPECT_TRUE(peak.dx == 0.0f);
    EXPECT_TRUE(peak.dy == 0.0f);
    EXPECT_TRUE(peak.value == 0.5f);
}

TEST(K6KnownValues, NegativeResponses)
{
    for (int i = 0; i < 8 * 8; i++) response[i] = -2.0f;
    response[3 * 8 + 3] = -1.0f;
    const ref::K6Peak peak = ref::k6_peak_scalar(response, 8, 8);
    EXPECT_TRUE(peak.dx == 3.0f);
    EXPECT_TRUE(peak.dy == 3.0f);
    EXPECT_TRUE(peak.value == -1.0f);
}
