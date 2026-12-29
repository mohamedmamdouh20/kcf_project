/*
 * The whole tracker on real frames, first with the scalar kernels, then with the fastest version
 * of each: RVV for K2, K4, K5 and K6, scalar for K1 and K3 (both runs use the same code there,
 * so their speedup is about 1; the RVV versions are measured in K1_benchmark and K3_benchmark).
 * Prints cycles and instructions per stage, the total, and the speedup.
 *
 * Frame 1 only trains and is not timed. The next frames run the full tracker, with the scale
 * search: one frame on gem5, because a longer run needed more memory than the computer had, and
 * two on QEMU. The FFT is scalar in both runs.
 * Every step prints a line when it is done, so a stopped run still shows its results so far.
 *
 * gem5 stops after 40 million instructions by default, which is too few: configure with
 *     -DGEM5_EXTRA_ARGS="--disable-difftest;--maxinsts=2000000000"
 * On QEMU the counters are not cycles; that run only checks the result.
 */
#include "kcf_benchmark.hpp"

#ifdef RISCV_QEMU
static constexpr int FRAMES = kcf_seq_frames;
#else
static constexpr int FRAMES = 2;                 // 1 to train + 1 timed
#endif
static_assert(FRAMES >= 2 && FRAMES <= kcf_seq_frames);

static ref::KcfState state;

struct Run
{
    ref::KcfFlowStats stats;
    uint64_t          cycles, instructions;
    ref::KcfBox       box[FRAMES];
};
static Run scalar_run, rvv_run;

static void Track(const char *name, Image<uint8_t> &frame, int kernels, Run &run)
{
    ref::KcfParams params = ref::KCF_DEFAULT_PARAMS;
    params.rvv = kernels;
    LoadFrame(frame, 0);
    ref::kcf_flow_init(state, frame, FirstBox(), params);
    printf("%s: trained on frame 1\n", name);
    for (int f = 1; f < FRAMES; f++)
    {
        LoadFrame(frame, f);
        Timer timer;
        timer.Start();
        run.box[f] = ref::kcf_flow(state, frame, &run.stats);
        timer.Stop();
        run.cycles       += timer.ElapsedCycles();
        run.instructions += timer.ElapsedInstructions();
        printf("%s: frame %d done, %llu cycles, %llu instr\n", name, f + 1,
               (unsigned long long)timer.ElapsedCycles(), (unsigned long long)timer.ElapsedInstructions());
    }
}

static float Abs(float v) { return v < 0 ? -v : v; }

static void PrintRow(const char *name, uint64_t sc, uint64_t si, uint64_t vc, uint64_t vi, uint64_t total)
{
    printf("%s: scalar %llu cycles, %llu instr | rvv %llu cycles, %llu instr | speedup %.2f x | %.1f %% of the rvv time\n",
           name, (unsigned long long)sc, (unsigned long long)si, (unsigned long long)vc, (unsigned long long)vi,
           vc ? (double)sc / (double)vc : 0.0, total ? 100.0 * (double)vc / (double)total : 0.0);
}

int main()
{
    EnableVectorUnit();
    const int timed = FRAMES - 1;
    printf("KCF benchmark: %d x %d, %d timed frame(s), numbers per frame\n", kcf_seq_width, kcf_seq_height, timed);

    Image<uint8_t> frame(kcf_seq_width, kcf_seq_height);
    Track("scalar", frame, ref::KCF_SCALAR, scalar_run);
    Track("rvv", frame, ref::KCF_RVV_FASTEST, rvv_run);

    for (int k = 0; k < ref::KCF_STAGES; k++)
    {
        const ref::KcfStageCount &s = scalar_run.stats.stage[k], &v = rvv_run.stats.stage[k];
        PrintRow(ref::kcf_stage_name(k), s.cycles / timed, s.instructions / timed,
                 v.cycles / timed, v.instructions / timed, rvv_run.cycles / timed);
    }
    PrintRow("whole tracker", scalar_run.cycles / timed, scalar_run.instructions / timed,
             rvv_run.cycles / timed, rvv_run.instructions / timed, rvv_run.cycles / timed);

    // Correct: both versions give the same box, close to the one marked by hand (KCF's usual
    // limit is 20 pixels between the centres).
    bool correct = true;
    for (int f = 1; f < FRAMES; f++)
    {
        const ref::KcfBox &a = scalar_run.box[f], &b = rvv_run.box[f];
        const float *truth = kcf_seq_gt[f];
        printf("frame %d: scalar box %.2f %.2f %.2f %.2f, rvv box %.2f %.2f %.2f %.2f, marked %.0f %.0f %.0f %.0f\n",
               f + 1, a.x, a.y, a.w, a.h, b.x, b.y, b.w, b.h, truth[0], truth[1], truth[2], truth[3]);
        const float dx = b.x + b.w / 2 - truth[0] - truth[2] / 2, dy = b.y + b.h / 2 - truth[1] - truth[3] / 2;
        correct = correct && Abs(a.x - b.x) < 0.01f && Abs(a.y - b.y) < 0.01f && Abs(a.w - b.w) < 0.01f
                          && Abs(a.h - b.h) < 0.01f && dx * dx + dy * dy < 400.0f;
    }
    return Finish(correct);
}
