#include "KCF_flow.hpp"

namespace
{
constexpr float KCF_MIN_RESIZE = 0.2f;    /* the box stays within 0.2 .. 5 times its first size */
constexpr float KCF_MAX_RESIZE = 5.0f;

/* Whole-pixel position: drops the fraction, as the integer rectangles in KCFcpp do, but ignores
   rounding noise from K6. Without the margin, 29.99999 instead of 30 would move the window by a
   whole pixel, and a target that stands still would slowly drift. */
constexpr float KCF_ROUNDING_NOISE = 0.001f;
int whole_pixel(float v) { return (int)(v + KCF_ROUNDING_NOISE); }

int round_to_cell_pairs(int side)
{
    /* An even number of cells, always adding one pair (KCFcpp's rule). */
    const int rounded = side / ref::KCF_CELL_PAIR * ref::KCF_CELL_PAIR + ref::KCF_CELL_PAIR;
    return rounded < ref::KCF_MIN_SIDE ? ref::KCF_MIN_SIDE : rounded;
}

/* The frame area to look at: centred on the box, patch size times scale. In whole
   pixels, as in KCFcpp. */
ref::K1Roi search_window(const ref::KcfState &s, float resize)
{
    const float cx = s.box.x + s.box.w / 2.0f;
    const float cy = s.box.y + s.box.h / 2.0f;
    ref::K1Roi roi;
    roi.w = (int)(resize * s.scale * (float)s.patch_w);
    roi.h = (int)(resize * s.scale * (float)s.patch_h);
    if (roi.w < 1) roi.w = 1;
    if (roi.h < 1) roi.h = 1;
    roi.x = whole_pixel(cx - (float)(roi.w / 2));
    roi.y = whole_pixel(cy - (float)(roi.h / 2));
    return roi;
}

/* K1 -> K2 -> K3 -> K4 -> FFT: spectrum of the features around the box, in s.zr, s.zi. */
template <ImageType Type>
void extract_features(ref::KcfState &s, const Image<uint8_t, Type> &frame, float resize)
{
    using namespace ref;
    constexpr int CHANNELS = (Type == ImageType::GRAY) ? 1 : 3;
    k1_resize_scalar(frame, search_window(s, resize), s.patch_w, s.patch_h, s.patch);
    k2_gradient_scalar(s.patch, s.patch_w, s.patch_h, CHANNELS, s.mag, s.bin);
    k3_histogram_scalar(s.mag, s.bin, s.patch_w, s.patch_h, s.hist, s.hist_work);
    k4_normalize_hann_scalar(s.hist, s.hann, s.grid_w, s.grid_h, s.params.alpha, s.features, s.energy);
    k5_spectra(s.features, K4_FEATURES, s.model.rows, s.model.cols, s.zr, s.zi);
}

/* K1 .. K6: where is the target if its size changed by the factor resize? */
template <ImageType Type>
ref::K6Peak detect(ref::KcfState &s, const Image<uint8_t, Type> &frame, float resize)
{
    extract_features(s, frame, resize);
    ref::k5_detect_scalar(s.model, s.zr, s.zi, s.response, s.work);
    return ref::k6_peak_scalar(s.response, s.model.rows, s.model.cols);
}

bool size_allowed(const ref::KcfState &s, float resize)
{
    const float w = s.box.w * resize, h = s.box.h * resize;
    return w >= KCF_MIN_RESIZE * s.start_w && w <= KCF_MAX_RESIZE * s.start_w &&
           h >= KCF_MIN_RESIZE * s.start_h && h <= KCF_MAX_RESIZE * s.start_h;
}

/* Keep a pixel or two of the box inside the frame, so that there is something to see. The two
   margins are for the left / top and for the right / bottom edge; the values are KCFcpp's. */
void keep_in_frame(ref::KcfBox &b, int frame_w, int frame_h, float low_margin, float high_margin)
{
    if (b.x + b.w <= 0.0f) b.x = -b.w + low_margin;
    if (b.y + b.h <= 0.0f) b.y = -b.h + low_margin;
    if (b.x >= (float)(frame_w - 1)) b.x = (float)frame_w - high_margin;
    if (b.y >= (float)(frame_h - 1)) b.y = (float)frame_h - high_margin;
}
}  // namespace

template <ImageType Type>
void ref::kcf_flow_init(KcfState &s, const Image<uint8_t, Type> &frame, KcfBox box, const KcfParams &params)
{
    assert(box.w >= 1.0f && box.h >= 1.0f);
    s.params  = params;
    s.box     = box;
    s.start_w = box.w;
    s.start_h = box.h;
    s.peak    = 0.0f;

    /* Patch size: target + background, longer side scaled to KCF_TEMPLATE. It never changes
       again: when the target grows, s.scale grows instead. KCF_MIN_SIDE only matters for
       extremely long or flat boxes: with fewer cells the Hann window would be all zeros. */
    const int padded_w = (int)(box.w * params.padding);
    const int padded_h = (int)(box.h * params.padding);
    s.scale   = (float)(padded_w >= padded_h ? padded_w : padded_h) / (float)KCF_TEMPLATE;
    s.patch_w = round_to_cell_pairs((int)((float)padded_w / s.scale));
    s.patch_h = round_to_cell_pairs((int)((float)padded_h / s.scale));
    s.grid_w  = s.patch_w / K3_CELL;
    s.grid_h  = s.patch_h / K3_CELL;

    const int rows = s.grid_h - 2, cols = s.grid_w - 2;          /* K4 drops the outer cells */
    k4_make_hann(rows, cols, s.hann);
    k5_make_labels(rows, cols, params.padding, params.label_sigma, s.yr, s.yi);
    const float inv_sigma2 = 1.0f / (params.sigma * params.sigma * (float)(rows * cols * K4_FEATURES));
    s.model = { rows, cols, K4_FEATURES, inv_sigma2, params.lambda, params.eta,
                s.xr, s.xi, s.ar, s.ai, s.yr, s.yi };
    s.work  = { s.kr, s.ki, s.tr, s.ti };

    extract_features(s, frame, 1.0f);
    k5_train_scalar(s.model, s.zr, s.zi, true, s.work);
}

template <ImageType Type>
ref::KcfBox ref::kcf_flow(KcfState &s, const Image<uint8_t, Type> &frame)
{
    keep_in_frame(s.box, frame.Width(), frame.Height(), 1.0f, 2.0f);
    const float cx = s.box.x + s.box.w / 2.0f;
    const float cy = s.box.y + s.box.h / 2.0f;

    /* Look at the old place, at the same size, a bit smaller and a bit larger. The best response
       wins, but a size change has to be clearly better (scale_weight), or the size would drift.
       If smaller already wins, larger is not tried: KCFcpp's third try would then start from the
       smaller size and only repeat the first one. */
    K6Peak      best        = detect(s, frame, 1.0f);
    float       best_resize = 1.0f;
    const float step        = s.params.scale_step;
    if (step != 1.0f)
    {
        const float resizes[2] = { 1.0f / step, step };
        for (const float resize : resizes)
        {
            if (best_resize != 1.0f || !size_allowed(s, resize)) continue;
            const K6Peak peak = detect(s, frame, resize);
            if (s.params.scale_weight * peak.value > best.value) { best = peak; best_resize = resize; }
        }
    }

    /* Move the centre: K6 gives cells, one cell is K3_CELL patch pixels, one patch pixel is
       s.scale frame pixels. */
    s.scale *= best_resize;
    s.box.w *= best_resize;
    s.box.h *= best_resize;
    s.box.x  = cx - s.box.w / 2.0f + best.dx * (float)K3_CELL * s.scale;
    s.box.y  = cy - s.box.h / 2.0f + best.dy * (float)K3_CELL * s.scale;
    s.peak   = best.value;
    keep_in_frame(s.box, frame.Width(), frame.Height(), 2.0f, 1.0f);

    /* Learn from the new place, so that the model follows slow changes of the target. */
    extract_features(s, frame, 1.0f);
    k5_train_scalar(s.model, s.zr, s.zi, false, s.work);
    return s.box;
}

template void ref::kcf_flow_init(KcfState &, const Image<uint8_t, ImageType::GRAY> &, KcfBox, const KcfParams &);
template void ref::kcf_flow_init(KcfState &, const Image<uint8_t, ImageType::RGB> &, KcfBox, const KcfParams &);
template ref::KcfBox ref::kcf_flow(KcfState &, const Image<uint8_t, ImageType::GRAY> &);
template ref::KcfBox ref::kcf_flow(KcfState &, const Image<uint8_t, ImageType::RGB> &);
