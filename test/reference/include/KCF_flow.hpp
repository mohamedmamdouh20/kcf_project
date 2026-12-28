#ifndef KCF_FLOW_H_
#define KCF_FLOW_H_

#include "image.hpp"
#include "K1_scalar.hpp"
#include "K2_scalar.hpp"
#include "K3_scalar.hpp"
#include "K4_scalar.hpp"
#include "K5_scalar.hpp"
#include "K6_scalar.hpp"

/* The whole KCF tracker: calls K1 .. K6 in the right order for every frame.
   The steps, the box and scale rules and the default settings are those of KCFcpp (the original
   author's code, HOG features, multi-scale, no Lab features). */
namespace ref
{
    /* The patch around the target is resized so that its longer side is about KCF_TEMPLATE
       pixels. Rounding up to whole pairs of cells can add 8, hence the largest side. */
    constexpr int KCF_TEMPLATE  = 96;
    constexpr int KCF_CELL_PAIR = 2 * K3_CELL;
    constexpr int KCF_MAX_SIDE  = KCF_TEMPLATE + KCF_CELL_PAIR;          /* 104 pixels        */
    constexpr int KCF_MIN_SIDE  = 3 * KCF_CELL_PAIR;                     /* 24: see kcf_flow_init */
    constexpr int KCF_MAX_GRID  = KCF_MAX_SIDE / K3_CELL;                /* 26 cells after K3 */
    constexpr int KCF_MAX_N     = (KCF_MAX_GRID - 2) * (KCF_MAX_GRID - 2);  /* 576 after K4   */
    constexpr int KCF_MAX_SPECTRUM = K4_FEATURES * KCF_MAX_N;

    typedef struct {
        float padding;               /* patch size / target size: how much background to see  */
        float sigma;                 /* K5: width of the Gaussian kernel                      */
        float lambda;                /* K5: regularization                                    */
        float eta;                   /* K5: learning rate                                     */
        float label_sigma;           /* K5: width of the wanted response / target size        */
        float alpha;                 /* K4: truncation                                        */
        float scale_step;            /* size ratio between two scales; 1 = never change size  */
        float scale_weight;          /* a size change must win by this margin                 */
        int   rvv;                   /* which kernels run their RVV version: KCF_RVV_ values added */
    } KcfParams;

    /* One bit per kernel, for KcfParams::rvv. Without a vector unit (the Windows tests) it must
       stay KCF_SCALAR. The FFT is always scalar. */
    enum {
        KCF_SCALAR = 0,
        KCF_RVV_K1 = 1, KCF_RVV_K2 = 2, KCF_RVV_K3 = 4, KCF_RVV_K4 = 8, KCF_RVV_K5 = 16, KCF_RVV_K6 = 32,
        KCF_RVV_ALL = 63,
        /* On XiangShan gem5 the scalar K1 and K3 are faster than the RVV ones. */
        KCF_RVV_FASTEST = KCF_RVV_K2 + KCF_RVV_K4 + KCF_RVV_K5 + KCF_RVV_K6
    };

    constexpr KcfParams KCF_DEFAULT_PARAMS = { 2.5f, 0.6f, 1e-4f, 0.012f, 0.125f, K4_ALPHA, 1.05f, 0.95f, KCF_SCALAR };

    /* Where the time goes, for the benchmark. K5_FFT is the FFT of the 31 feature maps; K5_DETECT
       and K5_TRAIN contain the FFTs that belong to the correlation itself. */
    enum KcfStage { KCF_K1, KCF_K2, KCF_K3, KCF_K4, KCF_K5_FFT, KCF_K5_DETECT, KCF_K5_TRAIN, KCF_K6, KCF_STAGES };
    const char *kcf_stage_name(int stage);

    typedef struct { uint64_t cycles, instructions, calls; } KcfStageCount;
    typedef struct { KcfStageCount stage[KCF_STAGES]; } KcfFlowStats;

    typedef struct { float x, y, w, h; } KcfBox;     /* top-left corner and size, frame pixels */

    /* Everything the tracker remembers, plus the memory the kernels work in. About 700 KB: make
       it static, not a local variable. Fixed arrays because bare metal has no std::vector. */
    typedef struct {
        KcfParams params;
        KcfBox    box;                               /* where the target is now               */
        float     start_w, start_h;                  /* its size in the first frame           */
        float     scale;                             /* frame pixels per patch pixel          */
        int       patch_w, patch_h;                  /* K1 output size, fixed after init      */
        int       grid_w, grid_h;                    /* cells after K3                        */
        float     peak;                              /* last frame: highest response          */

        K5Model   model;
        K5Work    work;

        float     patch[3 * KCF_MAX_SIDE * KCF_MAX_SIDE];                 /* K1 */
        float     mag[KCF_MAX_SIDE * KCF_MAX_SIDE];                       /* K2 */
        uint8_t   bin[KCF_MAX_SIDE * KCF_MAX_SIDE];
        float     hist[K3_BINS * KCF_MAX_GRID * KCF_MAX_GRID];            /* K3 */
        float     hist_work[k3_work_size(KCF_MAX_GRID, KCF_MAX_GRID)];
        float     hann[KCF_MAX_N];                                        /* K4 */
        float     energy[KCF_MAX_GRID * KCF_MAX_GRID];
        float     features[KCF_MAX_SPECTRUM];
        float     zr[KCF_MAX_SPECTRUM], zi[KCF_MAX_SPECTRUM];             /* K5: this frame  */
        float     xr[KCF_MAX_SPECTRUM], xi[KCF_MAX_SPECTRUM];             /*     the model   */
        float     ar[KCF_MAX_N], ai[KCF_MAX_N];
        float     yr[KCF_MAX_N], yi[KCF_MAX_N];
        float     kr[KCF_MAX_N], ki[KCF_MAX_N], tr[KCF_MAX_N], ti[KCF_MAX_N];
        float     response[KCF_MAX_N];                                    /* K6 input        */
    } KcfState;

    /* First frame: learn what is inside box.
       frame: GRAY, or RGB (3 interleaved channels, any order). All frames must be the same type.
       Limit: box.w and box.h >= 1. */
    template <ImageType Type>
    void kcf_flow_init(KcfState &s, const Image<uint8_t, Type> &frame, KcfBox box,
                       const KcfParams &params = KCF_DEFAULT_PARAMS);

    /* Every later frame: find the target, update the model, return the new box.
       stats: optional; the counts of every stage are added to it (RISC-V only). */
    template <ImageType Type>
    KcfBox kcf_flow(KcfState &s, const Image<uint8_t, Type> &frame, KcfFlowStats *stats = nullptr);

}  // namespace ref

#endif  // KCF_FLOW_H_
