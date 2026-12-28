#pragma once

// Shared by the KCF benchmarks: the frames, a prepared tracker, timing and checking.

#include "benchmark.hpp"
#include "reference_cv.hpp"
#include "kcf_rvv.hpp"
#include "kcf_seq.hpp"       // 3 gray frames of the "David" sequence, 320 x 240

constexpr int KCF_BENCH_LOOPS = 3;

inline void LoadFrame(Image<uint8_t> &image, int f)
{
    const uint8_t *from = kcf_seq_data + (long)f * kcf_seq_width * kcf_seq_height;
    uint8_t *to = image.GetPtr(0, 0);
    for (int i = 0; i < kcf_seq_width * kcf_seq_height; i++) to[i] = from[i];
}

inline ref::KcfBox FirstBox()
{
    return { kcf_seq_init[0], kcf_seq_init[1], kcf_seq_init[2], kcf_seq_init[3] };
}

// Runs the scalar tracker on the first frame. After it, state holds the real input and output of
// every kernel, so each benchmark works on the same data and sizes as the tracker does.
inline void PrepareTracker(ref::KcfState &state)
{
    Image<uint8_t> frame(kcf_seq_width, kcf_seq_height);
    LoadFrame(frame, 0);
    ref::kcf_flow_init(state, frame, FirstBox());
}

// Largest |a - b|; very large if a value is NaN.
inline float LargestDifference(const float *a, const float *b, int n)
{
    float largest = 0.0f;
    for (int i = 0; i < n; i++)
    {
        const float d = a[i] > b[i] ? a[i] - b[i] : b[i] - a[i];
        if (!(d <= largest)) largest = (d == d) ? d : 1e30f;
    }
    return largest;
}

// Compares both outputs, prints how many values are wrong, and returns whether all are right.
// limit: largest difference allowed; 0 = the same bits are expected.
inline bool SameOutput(const char *name, const float *scalar, const float *rvv, int n, float limit)
{
    int wrong = 0;
    for (int i = 0; i < n; i++)
        if (!(LargestDifference(scalar + i, rvv + i, 1) <= limit)) wrong++;
    printf("  check %s: %d of %d values wrong\n", name, wrong, n);
    return wrong == 0;
}

// Times both versions: one untimed run each, so that the data is in the caches for both, then
// the mean of KCF_BENCH_LOOPS runs. count = number of elements, for "per cycle" numbers.
template <typename Scalar, typename Rvv>
inline void CompareVersions(const char *name, int count, Scalar &&scalar, Rvv &&rvv)
{
    uint64_t scalar_cycles = 0, scalar_instrs = 0, rvv_cycles = 0, rvv_instrs = 0;
    scalar();
    rvv();
    for (int i = 0; i < KCF_BENCH_LOOPS; i++)
    {
        Timer timer_scalar, timer_rvv;
        timer_scalar.Start();
        scalar();
        timer_scalar.Stop();
        timer_rvv.Start();
        rvv();
        timer_rvv.Stop();
        scalar_cycles += timer_scalar.ElapsedCycles();
        scalar_instrs += timer_scalar.ElapsedInstructions();
        rvv_cycles    += timer_rvv.ElapsedCycles();
        rvv_instrs    += timer_rvv.ElapsedInstructions();
    }
    PrintTime(name, count, rvv_cycles / KCF_BENCH_LOOPS, rvv_instrs / KCF_BENCH_LOOPS,
              scalar_cycles / KCF_BENCH_LOOPS, scalar_instrs / KCF_BENCH_LOOPS);
}

// Last line of every benchmark; the build looks for these words. Returns the exit code.
inline int Finish(bool correct)
{
    if (correct) printf("Output is correct.\n");
    else         printf("Output is wrong!\n");
    return correct ? 0 : 1;
}

inline void EnableVectorUnit()
{
#ifdef RISCV_BAREMETAL
    riscv_enable_vector();     // nexus-am only turns on the scalar floating-point unit
#endif
}
