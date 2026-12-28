#include "gtest_lite.hpp"

#include <tuple>

#include "reference_cv.hpp"
#include "kcf_test_utils.hpp"

// Expected value: known in advance. The test draws every frame itself (a textured target on a
// textured background), so the true box of every frame is known.

static constexpr int FRAME_W = 160, FRAME_H = 120, FRAMES = 12;
static ref::KcfState state;

// Smooth random texture: random gray levels on a grid, interpolated in between.
class Texture
{
public:
    explicit Texture(unsigned int seed) { FillRandom(level_, SIZE * SIZE, 20.0f, 235.0f, seed); }
    float At(float x, float y) const                 // x and y in texture cells, >= 0
    {
        const int   x0 = (int)x, y0 = (int)y;
        const float fx = x - (float)x0, fy = y - (float)y0;
        const float top = Level(x0, y0) * (1 - fx) + Level(x0 + 1, y0) * fx;
        const float bot = Level(x0, y0 + 1) * (1 - fx) + Level(x0 + 1, y0 + 1) * fx;
        return top * (1 - fy) + bot * fy;
    }

private:
    static constexpr int SIZE = 32;
    float Level(int x, int y) const { return level_[(y % SIZE) * SIZE + x % SIZE]; }
    float level_[SIZE * SIZE];
};

template <ImageType Type>
static void Draw(Image<uint8_t, Type>& frame, const Texture& target, const Texture& background,
                 ref::KcfBox box, float zoom = 1.0f)
{
    constexpr int CHANNELS = (Type == ImageType::GRAY) ? 1 : 3;
    for (int y = 0; y < FRAME_H; y++)
        for (int x = 0; x < FRAME_W; x++)
        {
            const float u = ((float)x + 0.5f - box.x) / box.w, v = ((float)y + 0.5f - box.y) / box.h;
            const bool  inside = u >= 0.0f && u < 1.0f && v >= 0.0f && v < 1.0f;
            const float level  = inside ? target.At(u * 6.0f, v * 6.0f)
                                        : background.At(320.0f + (float)(x - FRAME_W / 2) / (9.0f * zoom),
                                                        320.0f + (float)(y - FRAME_H / 2) / (9.0f * zoom));
            for (int c = 0; c < CHANNELS; c++)       // channel 1 has the strongest contrast
                frame.SetPixel(x, y, (uint8_t)(c == 1 ? level : 0.5f * level + 20.0f), c);
        }
}

static float Abs(float v) { return v < 0 ? -v : v; }

// Change per frame: centre in pixels, and size. The size changes like a camera zoom: target and
// background together.
struct Path { float dx, dy, resize; };

// Limits. The tracker looks at whole pixels and tries sizes in steps of 5 %, so it is never
// exact. KCFcpp itself, run on these scenes (RGB), is up to 2.7 pixels off, and up to 11 % off in
// size while the size changes. On 200 other random scenes with a changing size (gray), the largest
// size error was 20 % for KCFcpp and 19 % for this tracker.
static constexpr float MAX_CENTRE_ERROR = 3.0f;
static constexpr float MAX_SIZE_ERROR   = 0.11f;     // the size stays the same: two steps
static constexpr float MAX_ZOOM_ERROR   = 0.20f;     // the size changes: four steps

// Tracks the target along the path. Returns the largest centre error in pixels, and in
// size_error the largest relative error of the width.
template <ImageType Type>
static float Track(ref::KcfBox truth, Path path, float& size_error)
{
    const Texture target(11), background(22);
    Image<uint8_t, Type> frame(FRAME_W, FRAME_H);
    Draw(frame, target, background, truth);
    ref::kcf_flow_init(state, frame, truth);

    float worst = 0.0f;
    size_error = 0.0f;
    float zoom = 1.0f;
    for (int i = 1; i < FRAMES; i++)
    {
        const float cx = truth.x + truth.w / 2 + path.dx, cy = truth.y + truth.h / 2 + path.dy;
        truth.w *= path.resize;
        truth.h *= path.resize;
        zoom    *= path.resize;
        truth.x = cx - truth.w / 2;
        truth.y = cy - truth.h / 2;
        Draw(frame, target, background, truth, zoom);

        const ref::KcfBox found = ref::kcf_flow(state, frame);
        const float ex = Abs(found.x + found.w / 2 - cx), ey = Abs(found.y + found.h / 2 - cy);
        const float es = Abs(found.w / truth.w - 1.0f);
        if (ex > worst) worst = ex;
        if (ey > worst) worst = ey;
        if (es > size_error) size_error = es;
    }
    return worst;
}

enum class Shape { SQUARE, WIDE, TALL };

class KcfFlowTest : public ::testing::TestWithParam<std::tuple<Shape, int, int>>
{
};

static ref::KcfBox StartBox(Shape shape)
{
    switch (shape)
    {
        case Shape::SQUARE: return { 60, 42, 36, 36 };
        case Shape::WIDE:   return { 55, 48, 48, 24 };
        default:            return { 68, 36, 24, 46 };
    }
}

TEST_P(KcfFlowTest, FollowsMovingTargetGray)
{
    const auto [shape, dx, dy] = GetParam();
    float size_error;
    const float error = Track<ImageType::GRAY>(StartBox(shape), { (float)dx, (float)dy, 1.0f }, size_error);
    EXPECT_TRUE(error <= MAX_CENTRE_ERROR);
    EXPECT_TRUE(size_error <= MAX_SIZE_ERROR);
}

TEST_P(KcfFlowTest, FollowsMovingTargetRgb)
{
    const auto [shape, dx, dy] = GetParam();
    float size_error;
    const float error = Track<ImageType::RGB>(StartBox(shape), { (float)dx, (float)dy, 1.0f }, size_error);
    EXPECT_TRUE(error <= MAX_CENTRE_ERROR);
    EXPECT_TRUE(size_error <= MAX_SIZE_ERROR);
}

INSTANTIATE_TEST_SUITE_P(ShapesAndSpeeds, KcfFlowTest,
    ::testing::Combine(
        ::testing::Values(Shape::SQUARE, Shape::WIDE, Shape::TALL),
        ::testing::Values(-3, 0, 4),                 // pixels per frame
        ::testing::Values(-2, 0, 3)));

// The same picture again and again must not move the box at all. Several start positions, because
// rounding noise only matters when the search window lands exactly on a pixel.
TEST(KcfFlowKnownValues, StandingTargetDoesNotDrift)
{
    int drifted = 0;
    for (const Shape shape : { Shape::SQUARE, Shape::WIDE, Shape::TALL })
        for (int shift = 0; shift < 6; shift++)
        {
            ref::KcfBox box = StartBox(shape);
            box.x += (float)(3 * shift);
            box.y -= (float)(2 * shift);
            float size_error;
            if (Track<ImageType::RGB>(box, { 0, 0, 1.0f }, size_error) > 0.01f || size_error != 0.0f) ++drifted;
        }
    EXPECT_EQ(0, drifted);
}

TEST(KcfFlowKnownValues, FollowsSizeChanges)
{
    float size_error;
    EXPECT_TRUE(Track<ImageType::GRAY>({ 62, 42, 36, 36 }, { 0, 0, 1.03f }, size_error) <= MAX_CENTRE_ERROR);
    EXPECT_TRUE(size_error <= MAX_ZOOM_ERROR);       // without the size search: 0.28
    EXPECT_TRUE(Track<ImageType::GRAY>({ 56, 36, 48, 48 }, { 0, 0, 0.97f }, size_error) <= MAX_CENTRE_ERROR);
    EXPECT_TRUE(size_error <= MAX_ZOOM_ERROR);       // without: 0.40
}

// The box may leave the frame or be very thin: the tracker must stay inside its fixed memory
// and return usable numbers.
TEST(KcfFlowKnownValues, SurvivesExtremeBoxes)
{
    const Texture target(11), background(22);
    Image<uint8_t> frame(FRAME_W, FRAME_H);
    const ref::KcfBox boxes[] = { { -20, -20, 24, 24 }, { 150, 110, 40, 40 }, { 10, 50, 140, 4 },
                                  { 80, 2, 3, 110 }, { 70, 60, 1, 1 }, { 0, 0, 160, 120 } };
    for (const ref::KcfBox& box : boxes)
    {
        Draw(frame, target, background, box);
        ref::kcf_flow_init(state, frame, box);
        EXPECT_TRUE(state.patch_w <= ref::KCF_MAX_SIDE && state.patch_h <= ref::KCF_MAX_SIDE);
        for (int i = 0; i < 5; i++)
        {
            const ref::KcfBox found = ref::kcf_flow(state, frame);
            EXPECT_TRUE(found.w > 0.0f && found.h > 0.0f);                    // false for NaN
            EXPECT_TRUE(found.x < FRAME_W && found.x + found.w > 0.0f);
            EXPECT_TRUE(found.y < FRAME_H && found.y + found.h > 0.0f);
        }
    }
}

#ifdef __riscv_vector
// The whole tracker with RVV kernels must follow the scalar one: every kernel alone, then all.
// A target that moves and grows, so that the size search is used too.
template <ImageType Type>
static float LargestBoxDifference(int kernels)
{
    static ref::KcfState rvv_state;
    const Texture target(11), background(22);
    Image<uint8_t, Type> frame(FRAME_W, FRAME_H);
    ref::KcfBox truth = { 50, 36, 36, 30 };
    ref::KcfParams params = ref::KCF_DEFAULT_PARAMS;
    Draw(frame, target, background, truth);
    ref::kcf_flow_init(state, frame, truth, params);
    params.rvv = kernels;
    ref::kcf_flow_init(rvv_state, frame, truth, params);

    float largest = 0.0f, zoom = 1.0f;
    for (int i = 1; i < FRAMES; i++)
    {
        zoom *= 1.03f;
        truth = { truth.x + 1.5f, truth.y + 1.0f, truth.w * 1.03f, truth.h * 1.03f };
        Draw(frame, target, background, truth, zoom);
        const ref::KcfBox a = ref::kcf_flow(state, frame), b = ref::kcf_flow(rvv_state, frame);
        for (const float d : { Abs(a.x - b.x), Abs(a.y - b.y), Abs(a.w - b.w), Abs(a.h - b.h) })
            if (!(d <= largest)) largest = d;
    }
    return largest;
}

class KcfFlowRvvTest : public ::testing::TestWithParam<int>
{
};

TEST_P(KcfFlowRvvTest, SameBoxesAsScalar)
{
    EXPECT_TRUE(LargestBoxDifference<ImageType::GRAY>(GetParam()) <= 0.01f);
    EXPECT_TRUE(LargestBoxDifference<ImageType::RGB>(GetParam()) <= 0.01f);
}

INSTANTIATE_TEST_SUITE_P(Kernels, KcfFlowRvvTest,
    ::testing::Values((int)ref::KCF_RVV_K1, (int)ref::KCF_RVV_K2, (int)ref::KCF_RVV_K3, (int)ref::KCF_RVV_K4,
                      (int)ref::KCF_RVV_K5, (int)ref::KCF_RVV_K6, (int)ref::KCF_RVV_ALL,
                      (int)ref::KCF_RVV_FASTEST));
#endif  // __riscv_vector
