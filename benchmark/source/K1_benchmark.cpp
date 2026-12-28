// K1: ref::k1_resize_scalar vs vec::k1_resize_rvv on the search window of the first David frame.
#include "kcf_benchmark.hpp"

static ref::KcfState state;
static float out_scalar[ref::KCF_MAX_SIDE * ref::KCF_MAX_SIDE], out_rvv[ref::KCF_MAX_SIDE * ref::KCF_MAX_SIDE];

int main()
{
    EnableVectorUnit();
    PrepareTracker(state);
    Image<uint8_t> frame(kcf_seq_width, kcf_seq_height);
    LoadFrame(frame, 0);

    const int w = state.patch_w, h = state.patch_h;
    ref::K1Roi roi;                              // the window the tracker cuts out, see KCF_flow.cpp
    roi.w = (int)(state.scale * (float)w);
    roi.h = (int)(state.scale * (float)h);
    roi.x = (int)(state.box.x + state.box.w / 2) - roi.w / 2;
    roi.y = (int)(state.box.y + state.box.h / 2) - roi.h / 2;
    printf("K1 benchmark: window %d x %d to patch %d x %d\n", roi.w, roi.h, w, h);

    CompareVersions("K1 resize", w * h,
        [&] { ref::k1_resize_scalar(frame, roi, w, h, out_scalar); },
        [&] { vec::k1_resize_rvv(frame, roi, w, h, out_rvv); });
    return Finish(LargestDifference(out_scalar, out_rvv, w * h) == 0.0f);
}
