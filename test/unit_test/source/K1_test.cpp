#include "gtest_lite.hpp"

#include <tuple>

#include "reference_cv.hpp"
#include "kcf_test_utils.hpp"

// Expected value: bilinear interpolation written directly from its definition, in double
// precision, for one pixel at a time and without the tables of the kernel.

static constexpr int FRAME_W = 61, FRAME_H = 47;
static constexpr int MAX_OUT = 70;
static constexpr double TOLERANCE = 0.01;            // of 255 gray levels

enum class RoiCase { INSIDE, OVER_TOP_LEFT, OVER_BOTTOM_RIGHT, LARGER_THAN_FRAME };

static ref::K1Roi MakeRoi(RoiCase roi_case)
{
    switch (roi_case)
    {
        case RoiCase::INSIDE:            return { 10, 8, 33, 27 };
        case RoiCase::OVER_TOP_LEFT:     return { -9, -14, 40, 35 };
        case RoiCase::OVER_BOTTOM_RIGHT: return { 41, 30, 37, 29 };
        default:                         return { -10, -6, 90, 71 };
    }
}

static int Clamp(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }

template <ImageType Type>
static double ExpectedPixel(const Image<uint8_t, Type>& in, ref::K1Roi roi, int out_w, int out_h,
                            int x, int y, int c)
{
    // Position inside the ROI, limited to the centres of its first and last pixel.
    double px = (x + 0.5) * roi.w / out_w - 0.5;
    double py = (y + 0.5) * roi.h / out_h - 0.5;
    if (px < 0) px = 0;
    if (py < 0) py = 0;
    if (px > roi.w - 1) px = roi.w - 1;
    if (py > roi.h - 1) py = roi.h - 1;

    // Weighted sum of the four pixels around it.
    const int x0 = (int)px, y0 = (int)py;
    double sum = 0.0;
    for (int j = 0; j < 2; j++)
        for (int i = 0; i < 2; i++)
        {
            const double wx = i ? px - x0 : 1.0 - (px - x0);
            const double wy = j ? py - y0 : 1.0 - (py - y0);
            sum += wx * wy * in.GetPixel(Clamp(roi.x + x0 + i, FRAME_W), Clamp(roi.y + y0 + j, FRAME_H), c);
        }
    return sum;
}

template <ImageType Type>
static int CountMismatches(int out_w, int out_h, ref::K1Roi roi)
{
    constexpr int CHANNELS = (Type == ImageType::GRAY) ? 1 : 3;
    static float out[3 * MAX_OUT * MAX_OUT];

    Image<uint8_t, Type> frame(FRAME_W, FRAME_H);
    RandomInt<uint8_t> random(0, 255);
    for (int y = 0; y < FRAME_H; y++)
        for (int x = 0; x < FRAME_W; x++)
            for (int c = 0; c < CHANNELS; c++) frame.SetPixel(x, y, random.get(), c);

    ref::k1_resize_scalar(frame, roi, out_w, out_h, out);

    MismatchCounter mismatches;
    for (int c = 0; c < CHANNELS; c++)
        for (int y = 0; y < out_h; y++)
            for (int x = 0; x < out_w; x++)
            {
                const int i = (c * out_h + y) * out_w + x;
                mismatches.Check("patch", i, ExpectedPixel(frame, roi, out_w, out_h, x, y, c), out[i], TOLERANCE);
            }
    return mismatches.Count();
}

class K1Test : public ::testing::TestWithParam<std::tuple<int, int, RoiCase>>
{
};

TEST_P(K1Test, GrayMatchesDefinition)
{
    const auto [out_w, out_h, roi_case] = GetParam();
    EXPECT_EQ(0, CountMismatches<ImageType::GRAY>(out_w, out_h, MakeRoi(roi_case)));
}

TEST_P(K1Test, RgbMatchesDefinition)
{
    const auto [out_w, out_h, roi_case] = GetParam();
    EXPECT_EQ(0, CountMismatches<ImageType::RGB>(out_w, out_h, MakeRoi(roi_case)));
}

// VL = VLEN/SEW = 128/32 = 4 floats per vector register; the loop is over the width.
INSTANTIATE_TEST_SUITE_P(OutputSizesAndRois, K1Test,
    ::testing::Combine(
        ::testing::Values(1, 3, 16, 31, 70),     // smaller than, equal to and larger than the ROI
        ::testing::Values(1, 29, 64),
        ::testing::Values(RoiCase::INSIDE, RoiCase::OVER_TOP_LEFT, RoiCase::OVER_BOTTOM_RIGHT,
                          RoiCase::LARGER_THAN_FRAME)));

TEST(K1KnownValues, SameSizeCopiesPixels)
{
    Image<uint8_t> frame(FRAME_W, FRAME_H);
    RandomInt<uint8_t> random(0, 255);
    random.ImageRandomInitialize(frame);
    static float out[20 * 10];
    ref::k1_resize_scalar(frame, { 5, 7, 20, 10 }, 20, 10, out);

    int wrong = 0;
    for (int y = 0; y < 10; y++)
        for (int x = 0; x < 20; x++)
            if (out[y * 20 + x] != (float)frame.GetPixel(5 + x, 7 + y)) ++wrong;
    EXPECT_EQ(0, wrong);
}

// Worked out by hand: two pixels 0 and 100 stretched to four.
TEST(K1KnownValues, EnlargeTwoPixelsToFour)
{
    Image<uint8_t> frame(2, 1);
    frame.SetPixel(0, 0, 0);
    frame.SetPixel(1, 0, 100);
    float out[4];
    ref::k1_resize_scalar(frame, { 0, 0, 2, 1 }, 4, 1, out);
    EXPECT_TRUE(out[0] == 0.0f);
    EXPECT_TRUE(out[1] == 25.0f);
    EXPECT_TRUE(out[2] == 75.0f);
    EXPECT_TRUE(out[3] == 100.0f);
}
