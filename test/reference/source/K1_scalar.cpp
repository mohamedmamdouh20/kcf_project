#include "K1_scalar.hpp"
#include "riscv_math.hpp"   // <cmath> is not available on bare metal

static inline int clamp_index(int i, int n)
{
    if (i < 0) return 0;
    return (i < n) ? i : n - 1;
}

/* a + f * (b - a) with a fused multiply-add: the same rounding as RVV vfmacc */
static inline float lerp(float a, float b, float f) { return fmaf(f, b - a, a); }

void ref::k1_axis(int roi_start, int roi_len, int frame_len, int out_len, K1Axis &axis)
{
    const float step = (float)roi_len / (float)out_len;      /* ROI pixels per output pixel */
    for (int j = 0; j < out_len; j++)
    {
        /* + 0.5 and - 0.5 line up pixel centres, not pixel corners (as cv::resize does) */
        const float pos  = fmaf((float)j + 0.5f, step, -0.5f);
        const float base = floorf(pos);
        axis.frac[j] = pos - base;

        /* Clamp both neighbours on their own. When enlarging, the first position is < 0: then
           both become index 0 and the weight no longer matters. Clamping i0 first and taking
           i0 + 1 would wrongly mix in the second pixel.
           First clamp to the ROI (resize border), then to the frame (replicate border). */
        const int left = (int)base;
        axis.i0[j] = clamp_index(roi_start + clamp_index(left, roi_len), frame_len);
        axis.i1[j] = clamp_index(roi_start + clamp_index(left + 1, roi_len), frame_len);
    }
}

template <ImageType Type>
void ref::k1_resize_scalar(const Image<uint8_t, Type>& in, K1Roi roi, int out_w, int out_h, float *out)
{
    assert(roi.w > 0 && roi.h > 0);
    assert(out_w > 0 && out_w <= K1_MAX_T && out_h > 0 && out_h <= K1_MAX_T);
    constexpr int CHANNELS = (Type == ImageType::GRAY) ? 1 : 3;

    /* The column positions are the same for every row, so compute them once. */
    K1Axis cols, rows;
    k1_axis(roi.x, roi.w, in.Width(), out_w, cols);
    k1_axis(roi.y, roi.h, in.Height(), out_h, rows);

    for (int c = 0; c < CHANNELS; c++)
    {
        float *plane = out + c * out_w * out_h;
        for (int y = 0; y < out_h; y++)
        {
            const uint8_t *top_row = in.GetPtr(0, rows.i0[y]) + c;
            const uint8_t *bot_row = in.GetPtr(0, rows.i1[y]) + c;
            const float    fy      = rows.frac[y];

            for (int x = 0; x < out_w; x++)
            {
                const int   left  = cols.i0[x] * CHANNELS;
                const int   right = cols.i1[x] * CHANNELS;
                const float fx    = cols.frac[x];

                const float top = lerp(top_row[left], top_row[right], fx);
                const float bot = lerp(bot_row[left], bot_row[right], fx);
                plane[y * out_w + x] = lerp(top, bot, fy);
            }
        }
    }
}

template void ref::k1_resize_scalar(const Image<uint8_t, ImageType::GRAY>&, K1Roi, int, int, float *);
template void ref::k1_resize_scalar(const Image<uint8_t, ImageType::RGB>&, K1Roi, int, int, float *);
