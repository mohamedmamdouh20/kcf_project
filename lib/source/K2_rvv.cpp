#include "K2_rvv.hpp"
#include <cstddef>
#include <riscv_vector.h>

namespace
{
/* Gradient of vl pixels. p points at the first one, w is the row length. */
inline void differences(const float *p, ptrdiff_t w, size_t vl, vfloat32m4_t &gx, vfloat32m4_t &gy, vfloat32m4_t &sq)
{
    gx = __riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(p + 1, vl), __riscv_vle32_v_f32m4(p - 1, vl), vl);
    gy = __riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(p + w, vl), __riscv_vle32_v_f32m4(p - w, vl), vl);
    sq = __riscv_vfmacc_vv_f32m4(__riscv_vfmul_vv_f32m4(gx, gx, vl), gy, gy, vl);
}

/* ref::k2_orientation_bin for vl pixels. The scalar if / else becomes masks (one bit per pixel)
   and merges: every pixel computes both outcomes, and the mask picks one.
   The bins are bytes in one register (e8m1). It has as many elements as the floats in four
   registers (e32m4), so the same vl and the same masks fit both. */
inline vuint8m1_t orientation_bins(vfloat32m4_t gx, vfloat32m4_t gy, size_t vl)
{
    vfloat32m4_t best = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    vuint8m1_t   bins = __riscv_vmv_v_x_u8m1(0, vl);
    for (int k = 0; k < ref::K2_DIRECTIONS; k++)
    {
        const vfloat32m4_t projection =
            __riscv_vfmacc_vf_f32m4(__riscv_vfmul_vf_f32m4(gy, ref::K2_SIN[k], vl), ref::K2_COS[k], gx, vl);
        const vbool8_t     opposite = __riscv_vmflt_vf_f32m4_b8(projection, 0.0f, vl);
        const vfloat32m4_t length   = __riscv_vfabs_v_f32m4(projection, vl);
        const vbool8_t     better   = __riscv_vmfgt_vv_f32m4_b8(length, best, vl);
        best = __riscv_vfmax_vv_f32m4(best, length, vl);
        bins = __riscv_vmerge_vxm_u8m1(bins, (uint8_t)k, better, vl);
        bins = __riscv_vmerge_vxm_u8m1(bins, (uint8_t)(k + ref::K2_DIRECTIONS),
                                       __riscv_vmand_mm_b8(better, opposite, vl), vl);
    }
    return bins;
}
}  // namespace

void vec::k2_gradient_rvv(const float *in, int w, int h, int channels, float *mag, uint8_t *bin)
{
    const ptrdiff_t plane = (ptrdiff_t)w * h;

    /* the outer ring has no gradient */
    for (int y = 0; y < h; y++)
    {
        mag[y * w] = mag[y * w + w - 1] = 0.0f;
        bin[y * w] = bin[y * w + w - 1] = 0;
    }
    for (int x = 0; x < w; )
    {
        const size_t vl = __riscv_vsetvl_e32m4(w - x);
        const vfloat32m4_t zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        const vuint8m1_t   none = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse32_v_f32m4(mag + x, zero, vl);
        __riscv_vse32_v_f32m4(mag + (h - 1) * w + x, zero, vl);
        __riscv_vse8_v_u8m1(bin + x, none, vl);
        __riscv_vse8_v_u8m1(bin + (h - 1) * w + x, none, vl);
        x += (int)vl;
    }

    for (int y = 1; y < h - 1; y++)
    {
        for (int x = 1; x < w - 1; )
        {
            /* e32m4: 16 pixels at a time with 128-bit registers */
            const size_t vl = __riscv_vsetvl_e32m4(w - 1 - x);
            const int    i  = y * w + x;

            vfloat32m4_t gx, gy, sq;
            differences(in + i, w, vl, gx, gy, sq);
            for (int c = 1; c < channels; c++)       /* keep the strongest channel of each pixel */
            {
                vfloat32m4_t cx, cy, csq;
                differences(in + c * plane + i, w, vl, cx, cy, csq);
                const vbool8_t stronger = __riscv_vmfgt_vv_f32m4_b8(csq, sq, vl);
                gx = __riscv_vmerge_vvm_f32m4(gx, cx, stronger, vl);
                gy = __riscv_vmerge_vvm_f32m4(gy, cy, stronger, vl);
                sq = __riscv_vmerge_vvm_f32m4(sq, csq, stronger, vl);
            }
            __riscv_vse32_v_f32m4(mag + i, __riscv_vfsqrt_v_f32m4(sq, vl), vl);
            __riscv_vse8_v_u8m1(bin + i, orientation_bins(gx, gy, vl), vl);
            x += (int)vl;
        }
    }
}
