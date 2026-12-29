/*
 * Runs the KCF tracker on a whole video and writes one box per frame. QEMU only: it reads and
 * writes files, which bare-metal gem5 programs cannot do. scripts/kcf_video.py prepares the
 * input, starts this program, scores the boxes and draws the video.
 *
 *     KCF_video_qemu FRAMES WIDTH HEIGHT X Y W H KERNELS BOXES
 *       FRAMES         file with all frames one after the other, 1 byte (gray) per pixel, no header
 *       WIDTH HEIGHT   size of one frame in pixels
 *       X Y W H        box of the target in frame 1: top-left corner and size in pixels
 *       KERNELS        which kernels use RVV: scalar, fastest (K2, K4, K5, K6) or all
 *       BOXES          output: one line x,y,w,h per frame
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "image.hpp"
#include "KCF_flow.hpp"

static ref::KcfState state;                      // static: about 700 KB, too large for the stack

static int KernelMask(const char *name)
{
    if (strcmp(name, "scalar") == 0)  return ref::KCF_SCALAR;
    if (strcmp(name, "fastest") == 0) return ref::KCF_RVV_FASTEST;
    if (strcmp(name, "all") == 0)     return ref::KCF_RVV_ALL;
    return -1;
}

int main(int argc, char **argv)
{
    if (argc != 10)
    {
        printf("usage: KCF_video FRAMES WIDTH HEIGHT X Y W H scalar|fastest|all BOXES\n");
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

    Image<uint8_t> frame(width, height);
    const size_t bytes = (size_t)width * height;
    int count = 0;
    for (; fread(frame.GetPtr(0, 0), 1, bytes, frames) == bytes; count++)
    {
        ref::KcfBox box = first;
        if (count == 0) ref::kcf_flow_init(state, frame, first, params);
        else            box = ref::kcf_flow(state, frame);
        fprintf(boxes, "%.3f,%.3f,%.3f,%.3f\n", box.x, box.y, box.w, box.h);
        if ((count + 1) % 50 == 0) { printf("%s: %d frames\n", argv[8], count + 1); fflush(stdout); }
    }
    fclose(frames);
    const bool written = fclose(boxes) == 0;
    printf("%s: finished, %d frames\n", argv[8], count);
    return (count > 0 && written) ? 0 : 1;
}
