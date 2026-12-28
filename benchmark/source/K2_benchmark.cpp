// K2: ref::k2_gradient_scalar vs vec::k2_gradient_rvv on the patch of the first David frame.
#include "kcf_benchmark.hpp"

static ref::KcfState state;
static float   mag_scalar[ref::KCF_MAX_SIDE * ref::KCF_MAX_SIDE], mag_rvv[ref::KCF_MAX_SIDE * ref::KCF_MAX_SIDE];
static uint8_t bin_scalar[ref::KCF_MAX_SIDE * ref::KCF_MAX_SIDE], bin_rvv[ref::KCF_MAX_SIDE * ref::KCF_MAX_SIDE];

int main()
{
    EnableVectorUnit();
    PrepareTracker(state);
    const int w = state.patch_w, h = state.patch_h;
    printf("K2 benchmark: patch %d x %d, 1 channel\n", w, h);

    CompareVersions("K2 gradients", w * h,
        [&] { ref::k2_gradient_scalar(state.patch, w, h, 1, mag_scalar, bin_scalar); },
        [&] { vec::k2_gradient_rvv(state.patch, w, h, 1, mag_rvv, bin_rvv); });

    int wrong_bins = 0;
    for (int i = 0; i < w * h; i++) wrong_bins += bin_scalar[i] != bin_rvv[i];
    printf("  check bins: %d of %d values wrong\n", wrong_bins, w * h);
    const bool same = SameOutput("magnitudes", mag_scalar, mag_rvv, w * h, 0.0f);
    return Finish(same && wrong_bins == 0);
}
