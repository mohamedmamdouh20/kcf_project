// K4: ref::k4_normalize_hann_scalar vs vec::k4_normalize_hann_rvv on the histograms of the first
// David frame.
#include "kcf_benchmark.hpp"

static ref::KcfState state;
static float out_scalar[ref::KCF_MAX_SPECTRUM], out_rvv[ref::KCF_MAX_SPECTRUM];

int main()
{
    EnableVectorUnit();
    PrepareTracker(state);
    const int cells = state.model.rows * state.model.cols;
    printf("K4 benchmark: %d x %d cells, %d features each\n", state.model.cols, state.model.rows, ref::K4_FEATURES);

    CompareVersions("K4 normalize", ref::K4_FEATURES * cells,
        [&] { ref::k4_normalize_hann_scalar(state.hist, state.hann, state.grid_w, state.grid_h,
                                            ref::K4_ALPHA, out_scalar, state.energy); },
        [&] { vec::k4_normalize_hann_rvv(state.hist, state.hann, state.grid_w, state.grid_h,
                                         ref::K4_ALPHA, out_rvv, state.energy); });
    return Finish(SameOutput("features", out_scalar, out_rvv, ref::K4_FEATURES * cells, 1e-5f));
}
