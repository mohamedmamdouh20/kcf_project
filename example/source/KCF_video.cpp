/*
 * Runs the KCF tracker on a whole video and writes one box per frame. QEMU only: it reads and
 * writes files, which bare-metal gem5 programs cannot do. scripts/kcf_video.py prepares the
 * input, starts this program, scores the boxes and draws the video.
 *
 *     KCF_video_qemu FRAMES WIDTH HEIGHT X Y W H KERNELS BOXES
 *       FRAMES         file with all frames one after the other, 1 byte (gray) per pixel, no header
 *       WIDTH HEIGHT   size of one frame in pixels
 *       X Y W H        box of the target in frame 1: top-left corner and size in pixels
 *       KERNELS        which kernels use RVV: scalar, fastest (K2, K4, K5, K6) or all;
 *                      or same_start: see below
 *       BOXES          output: one line x,y,w,h per frame
 *
 * same_start compares RVV with scalar one frame at a time: before every frame the RVV tracker is
 * put where the scalar tracker is. It keeps the model it learned itself, so K5 training is compared
 * as well. Every line gets two more numbers after the box:
 *   - the largest difference between the two response maps (K1 to K5), divided by the peak
 *   - 1 if K6 scalar and K6 RVV find the same peak in the same map, otherwise 0
 * The maps are compared, and not only the boxes, because the tracker makes all-or-nothing choices
 * after them: which cell is the highest, which whole pixel to start from. When two choices are
 * nearly tied, a rounding difference decides, and the boxes differ without any kernel being wrong.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "image.hpp"
#include "KCF_flow.hpp"
#include "kcf_rvv.hpp"

static ref::KcfState state;                      // static: about 700 KB, too large for the stack
static ref::KcfState scalar_state;               // only for same_start

static int KernelMask(const char *name)
{
    if (strcmp(name, "scalar") == 0)  return ref::KCF_SCALAR;
    if (strcmp(name, "fastest") == 0) return ref::KCF_RVV_FASTEST;
    if (strcmp(name, "all") == 0 || strcmp(name, "same_start") == 0) return ref::KCF_RVV_ALL;
    return -1;
}

/* Largest difference between the maps of the last search of both trackers, relative to the peak. */
static float MapDifference(const ref::KcfState &a, const ref::KcfState &b)
{
    float largest = 0.0f, peak = 0.0f;
    for (int i = 0; i < a.model.rows * a.model.cols; i++)
    {
        const float d = a.response[i] > b.response[i] ? a.response[i] - b.response[i] : b.response[i] - a.response[i];
        if (!(d <= largest)) largest = d;                    /* written so that NaN is kept */
        if (a.response[i] > peak) peak = a.response[i];
    }
    return largest / peak;
}

static bool SamePeak(const ref::KcfState &s)
{
    const ref::K6Peak a = ref::k6_peak_scalar(s.response, s.model.rows, s.model.cols);
    const ref::K6Peak b = vec::k6_peak_rvv(s.response, s.model.rows, s.model.cols);
    return a.value == b.value && a.dx == b.dx && a.dy == b.dy;
}

int main(int argc, char **argv)
{
    if (argc != 10)
    {
        printf("usage: KCF_video FRAMES WIDTH HEIGHT X Y W H scalar|fastest|all|same_start BOXES\n");
        return 2;
    }
    const int width = atoi(argv[2]), height = atoi(argv[3]);
    const ref::KcfBox first = { (float)atof(argv[4]), (float)atof(argv[5]), (float)atof(argv[6]), (float)atof(argv[7]) };
    const int kernels = KernelMask(argv[8]);
    if (width <= 0 || height <= 0 || first.w < 1 || first.h < 1 || kernels < 0)
    {
        printf("wrong size, box or kernels\n");
        return 2;
    }
    FILE *frames = fopen(argv[1], "rb");
    if (!frames) { printf("cannot open %s\n", argv[1]); return 2; }
    FILE *boxes = fopen(argv[9], "w");
    if (!boxes) { printf("cannot write %s\n", argv[9]); fclose(frames); return 2; }

    ref::KcfParams params = ref::KCF_DEFAULT_PARAMS;
    params.rvv = kernels;
    const bool same_start = strcmp(argv[8], "same_start") == 0;

    Image<uint8_t> frame(width, height);
    const size_t bytes = (size_t)width * height;
    int count = 0;
    for (; fread(frame.GetPtr(0, 0), 1, bytes, frames) == bytes; count++)
    {
        ref::KcfBox box = first;
        if (count == 0)
        {
            ref::kcf_flow_init(state, frame, first, params);
            if (same_start) ref::kcf_flow_init(scalar_state, frame, first);
        }
        else
        {
            if (same_start)
            {
                state.box   = scalar_state.box;
                state.scale = scalar_state.scale;
                ref::kcf_flow(scalar_state, frame);
            }
            box = ref::kcf_flow(state, frame);
        }
        fprintf(boxes, "%.3f,%.3f,%.3f,%.3f", box.x, box.y, box.w, box.h);
        if (same_start)
        {
            const bool searched = count > 0;                 /* frame 1 only learns */
            fprintf(boxes, ",%.3e,%d", searched ? MapDifference(scalar_state, state) : 0.0f,
                    searched ? (int)SamePeak(state) : 1);
        }
        fprintf(boxes, "\n");
        if ((count + 1) % 50 == 0) { printf("%s: %d frames\n", argv[8], count + 1); fflush(stdout); }
    }
    fclose(frames);
    const bool written = fclose(boxes) == 0;
    printf("%s: finished, %d frames\n", argv[8], count);
    return (count > 0 && written) ? 0 : 1;
}
