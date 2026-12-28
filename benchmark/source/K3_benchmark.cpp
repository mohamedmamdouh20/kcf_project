// K3: ref::k3_histogram_scalar vs vec::k3_histogram_rvv on the gradients of the first David frame.
#include "kcf_benchmark.hpp"

static ref::KcfState state;
static float hist_scalar[ref::K3_BINS * ref::KCF_MAX_GRID * ref::KCF_MAX_GRID];
static float hist_rvv[ref::K3_BINS * ref::KCF_MAX_GRID * ref::KCF_MAX_GRID];

int main()
{
    EnableVectorUnit();
    PrepareTracker(state);
    const int w = state.patch_w, h = state.patch_h;
    printf("K3 benchmark: patch %d x %d to %d x %d cells\n", w, h, state.grid_w, state.grid_h);

    CompareVersions("K3 histogram", w * h,
        [&] { ref::k3_histogram_scalar(state.mag, state.bin, w, h, hist_scalar, state.hist_work); },
        [&] { vec::k3_histogram_rvv(state.mag, state.bin, w, h, hist_rvv, state.hist_work); });

    // Another order of additions: allow one part in 100,000 of the largest value (about 5,000).
    return Finish(SameOutput("histogram", hist_scalar, hist_rvv, ref::K3_BINS * state.grid_w * state.grid_h, 0.05f));
}
