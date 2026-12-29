#include "gtest_lite.hpp"

#include <tuple>

#include "reference_cv.hpp"
#include "kcf_test_utils.hpp"
#ifdef __riscv_vector
#include "K3_rvv.hpp"
#endif

// Expected value: the histogram computed the other way round. The kernel goes over the pixels
// and gives votes to cells; here every cell collects the votes of all pixels, with the weight
// taken from the distance to its centre, in double precision.

static constexpr int MAX_W = 70, MAX_H = 27;
static constexpr int MAX_CELLS = (MAX_W / 4) * (MAX_H / 4);
static constexpr double REL_TOLERANCE = 1e-5;        // rounding only: sums in another order

static double TentWeight(int pixel, int cell)
{
    const double distance = (pixel + 0.5) - (cell * 4 + 2.0);
    const double weight   = 1.0 - (distance < 0 ? -distance : distance) / 4.0;
    return weight > 0 ? weight : 0.0;
}

class K3Test : public ::testing::TestWithParam<std::tuple<int, int>>
{
};

TEST_P(K3Test, MatchesDefinition)
{
    const auto [w, h] = GetParam();
    static float   mag[MAX_W * MAX_H], hist[ref::K3_BINS * MAX_CELLS];
    static float   work[ref::k3_work_size(MAX_W / 4, MAX_H / 4)];
    static uint8_t bin[MAX_W * MAX_H];

    FillRandom(mag, w * h, 0.0f, 360.0f, 1);
    RandomInt<uint8_t> random(0, 17);
    for (int i = 0; i < w * h; i++) bin[i] = random.get();

    ref::k3_histogram_scalar(mag, bin, w, h, hist, work);

    const int grid_w = w / 4, grid_h = h / 4, cells = grid_w * grid_h;
    MismatchCounter mismatches;
    for (int gy = 0; gy < grid_h; gy++)
        for (int gx = 0; gx < grid_w; gx++)
        {
            double expected[ref::K3_BINS] = {};
            for (int y = 0; y < grid_h * 4; y++)
                for (int x = 0; x < grid_w * 4; x++)
                {
                    const double vote = mag[y * w + x] * TentWeight(x, gx) * TentWeight(y, gy);
                    expected[bin[y * w + x] % 9] += vote;
                    expected[9 + bin[y * w + x]] += vote;
                }
            for (int b = 0; b < ref::K3_BINS; b++)
            {
                const int i = b * cells + gy * grid_w + gx;
                mismatches.Check("histogram", i, expected[b], hist[i], REL_TOLERANCE * expected[b]);
            }
        }
    EXPECT_EQ(0, mismatches.Count());
}

INSTANTIATE_TEST_SUITE_P(Sizes, K3Test,
    ::testing::Combine(
        ::testing::Values(4, 8, 12, 16, 20, 30, 36, 70),   // 1 to 17 cells; 30 and 70: pixels left over
        ::testing::Values(4, 8, 20, 27)));

// Worked out by hand: one pixel of strength 64 at (4, 4), the corner of cell (1, 1). Weights:
// 0.625 for its own cell and 0.375 for the neighbour, in each direction.
TEST(K3KnownValues, OnePixelVotesForFourCells)
{
    static float   mag[12 * 12], hist[ref::K3_BINS * 9], work[ref::k3_work_size(3, 3)];
    static uint8_t bin[12 * 12];
    mag[4 * 12 + 4] = 64.0f;
    bin[4 * 12 + 4] = 11;                             // signed bin 11 = unsigned bin 2
    ref::k3_histogram_scalar(mag, bin, 12, 12, hist, work);

    const float *signed_plane = hist + (9 + 11) * 9, *unsigned_plane = hist + 2 * 9;
    EXPECT_TRUE(signed_plane[4] == 25.0f);            // 64 * 0.625 * 0.625, cell (1, 1)
    EXPECT_TRUE(signed_plane[3] == 15.0f);            // 64 * 0.625 * 0.375, cell (0, 1)
    EXPECT_TRUE(signed_plane[1] == 15.0f);            //                     cell (1, 0)
    EXPECT_TRUE(signed_plane[0] == 9.0f);             // 64 * 0.375 * 0.375, cell (0, 0)
    EXPECT_TRUE(unsigned_plane[4] == 25.0f);

    float total = 0.0f;
    for (int i = 0; i < ref::K3_BINS * 9; i++) total += hist[i];
    EXPECT_TRUE(total == 128.0f);                     // 64 signed + 64 unsigned, nothing elsewhere
}

#ifdef __riscv_vector
// ---- RVV version ----
// The votes are added in another order, so the comparison is relative: all votes are positive,
// and an error of 1 in 100,000 of the bin is far below what the tracker can notice.
class K3RvvTest : public ::testing::TestWithParam<std::tuple<int, int, bool>>
{
};

TEST_P(K3RvvTest, MatchesScalar)
{
    const auto [w, h, same_bin] = GetParam();
    static float   mag[MAX_W * MAX_H], hist[ref::K3_BINS * MAX_CELLS], rvv_hist[ref::K3_BINS * MAX_CELLS];
    static float   work[ref::k3_work_size(MAX_W / 4, MAX_H / 4) + 1];
    static uint8_t bin[MAX_W * MAX_H];

    FillRandom(mag, w * h, 0.0f, 360.0f, 4);
    PortableRandom random(5);
    for (int i = 0; i < w * h; i++) bin[i] = same_bin ? 5 : (uint8_t)(random.Get() % 18);
    const int values = ref::K3_BINS * (w / 4) * (h / 4);

    ref::k3_histogram_scalar(mag, bin, w, h, hist, work);
    for (int start = 0; start < 2; start++)          // scratch memory at both kinds of address
    {
        for (int i = 0; i < values; i++) rvv_hist[i] = -1.0f;
        vec::k3_histogram_rvv(mag, bin, w, h, rvv_hist, work + start);
        MismatchCounter mismatches;
        for (int i = 0; i < values; i++) mismatches.Check("histogram", i, hist[i], rvv_hist[i], 1e-5 * hist[i]);
        EXPECT_EQ(0, mismatches.Count());
    }
}

// Rows of cells are finished 16 cells (64 pixels) at a time with 128-bit registers. All pixels in one
// bin is the hardest case for the votes: neighbouring cells then write to the same addresses.
INSTANTIATE_TEST_SUITE_P(Sizes, K3RvvTest,
    ::testing::Combine(
        ::testing::Values(4, 7, 12, 24, 28, 32, 36, 70),   // 1 to 17 cells; the votes go 4 cells at a time
        ::testing::Values(4, 8, 27),
        ::testing::Values(false, true)));
#endif  // __riscv_vector
