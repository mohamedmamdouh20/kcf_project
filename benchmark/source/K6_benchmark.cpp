// K6: ref::k6_peak_scalar vs vec::k6_peak_rvv on the response to the second David frame.
#include "kcf_benchmark.hpp"

static ref::KcfState state;

int main()
{
    EnableVectorUnit();
    PrepareTracker(state);
    Image<uint8_t> frame(kcf_seq_width, kcf_seq_height);
    LoadFrame(frame, 1);
    ref::kcf_flow(state, frame);

    const int rows = state.model.rows, cols = state.model.cols;
    printf("K6 benchmark: response map %d x %d\n", cols, rows);
    ref::K6Peak a = {}, b = {};
    CompareVersions("K6 peak", rows * cols,
        [&] { a = ref::k6_peak_scalar(state.response, rows, cols); },
        [&] { b = vec::k6_peak_rvv(state.response, rows, cols); });
    printf("  check peak: scalar %f %f %f, rvv %f %f %f\n", a.dx, a.dy, a.value, b.dx, b.dy, b.value);
    return Finish(a.dx == b.dx && a.dy == b.dy && a.value == b.value);
}
