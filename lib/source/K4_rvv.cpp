#include "K4_rvv.hpp"
#include <cfloat>
#include <cstddef>
#include <riscv_vector.h>

namespace
{
/* energy[i] = sum of the 9 squared unsigned bins of cell i. e32m8: 32 cells at a time with
   128-bit registers; the sum stays in registers for all 9 bins. */
void cell_energy(const float *hist, int cells, float *energy)
{
    for (int i = 0; i < cells; )
    {
        const size_t vl = __riscv_vsetvl_e32m8(cells - i);
        vfloat32m8_t sum = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        for (int b = 0; b < ref::K3_UNSIGNED; b++)
        {
            const vfloat32m8_t v = __riscv_vle32_v_f32m8(hist + b * cells + i, vl);
            sum = __riscv_vfmacc_vv_f32m8(sum, v, v, vl);
        }
        __riscv_vse32_v_f32m8(energy + i, sum, vl);
        i += (int)vl;
    }
}

/* Replace the energy of cell (y, x) by 1 / norm of the 2 x 2 block whose top-left cell is (y, x).
   Every block is used by 4 cells, so its slow square root and division are done once here, not
   4 times as in the scalar version. In place: a block only reads cells that come later. */
void block_inverse_norms(float *energy, int grid_w, int grid_h)
{
    for (int y = 0; y < grid_h - 1; y++)
    {
        float *top = energy + y * grid_w;
        const float *bottom = top + grid_w;
        for (int x = 0; x < grid_w - 1; )
        {
            const size_t vl = __riscv_vsetvl_e32m4(grid_w - 1 - x);
            vfloat32m4_t sum = __riscv_vfadd_vv_f32m4(__riscv_vle32_v_f32m4(top + x, vl),
                                                      __riscv_vle32_v_f32m4(top + x + 1, vl), vl);
            sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(bottom + x, vl), vl);
            sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(bottom + x + 1, vl), vl);
            const vfloat32m4_t norm = __riscv_vfadd_vf_f32m4(__riscv_vfsqrt_v_f32m4(sum, vl), FLT_EPSILON, vl);
            __riscv_vse32_v_f32m4(top + x, __riscv_vfrdiv_vf_f32m4(norm, 1.0f, vl), vl);
            x += (int)vl;
        }
    }
}

/* min(v / norm, alpha) */
inline vfloat32m2_t normalized(vfloat32m2_t v, vfloat32m2_t inv_norm, float alpha, size_t vl)
{
    return __riscv_vfmin_vf_f32m2(__riscv_vfmul_vv_f32m2(v, inv_norm, vl), alpha, vl);
}
}  // namespace

void vec::k4_normalize_hann_rvv(const float *hist, const float *hann, int grid_w, int grid_h,
                                float alpha, float *out, float *work)
{
    using namespace ref;
    const int cells     = grid_w * grid_h;
    const int out_w     = grid_w - 2, out_h = grid_h - 2;
    const int out_cells = out_w * out_h;
    const float BIN_SCALE     = 0.5f;            /* 1 / sqrt(4 blocks)       */
    const float TEXTURE_SCALE = 0.235702260f;    /* 1 / sqrt(18 signed bins) */

    cell_energy(hist, cells, work);
    block_inverse_norms(work, grid_w, grid_h);

    /* e32m2: 8 cells at a time with 128-bit registers. 12 values are alive at once (4 norms,
       4 texture sums, window, v, sum, t); at m2 they take 24 of the 32 registers, at m4 they
       would not fit and be spilled to memory. */
    for (int y = 0; y < out_h; y++)
    {
        for (int x = 0; x < out_w; )
        {
            const size_t vl       = __riscv_vsetvl_e32m2(out_w - x);
            const int    cell     = (y + 1) * grid_w + (x + 1);
            const int    out_cell = y * out_w + x;

            /* blocks in the order of the texture features: below-right, above-right, below-left,
               above-left */
            const vfloat32m2_t inv0 = __riscv_vle32_v_f32m2(work + cell, vl);
            const vfloat32m2_t inv1 = __riscv_vle32_v_f32m2(work + cell - grid_w, vl);
            const vfloat32m2_t inv2 = __riscv_vle32_v_f32m2(work + cell - 1, vl);
            const vfloat32m2_t inv3 = __riscv_vle32_v_f32m2(work + cell - grid_w - 1, vl);

            vfloat32m2_t texture0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            vfloat32m2_t texture1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            vfloat32m2_t texture2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            vfloat32m2_t texture3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            const vfloat32m2_t window = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(hann + out_cell, vl), BIN_SCALE, vl);

            for (int s = 0; s < K3_SIGNED; s++)
            {
                const vfloat32m2_t v = __riscv_vle32_v_f32m2(hist + (K3_UNSIGNED + s) * cells + cell, vl);
                vfloat32m2_t t = normalized(v, inv0, alpha, vl);
                vfloat32m2_t sum = t;
                texture0 = __riscv_vfadd_vv_f32m2(texture0, t, vl);
                t = normalized(v, inv1, alpha, vl);
                sum = __riscv_vfadd_vv_f32m2(sum, t, vl);
                texture1 = __riscv_vfadd_vv_f32m2(texture1, t, vl);
                t = normalized(v, inv2, alpha, vl);
                sum = __riscv_vfadd_vv_f32m2(sum, t, vl);
                texture2 = __riscv_vfadd_vv_f32m2(texture2, t, vl);
                t = normalized(v, inv3, alpha, vl);
                sum = __riscv_vfadd_vv_f32m2(sum, t, vl);
                texture3 = __riscv_vfadd_vv_f32m2(texture3, t, vl);
                __riscv_vse32_v_f32m2(out + s * out_cells + out_cell, __riscv_vfmul_vv_f32m2(sum, window, vl), vl);
            }
            for (int u = 0; u < K3_UNSIGNED; u++)
            {
                const vfloat32m2_t v = __riscv_vle32_v_f32m2(hist + u * cells + cell, vl);
                vfloat32m2_t sum = normalized(v, inv0, alpha, vl);
                sum = __riscv_vfadd_vv_f32m2(sum, normalized(v, inv1, alpha, vl), vl);
                sum = __riscv_vfadd_vv_f32m2(sum, normalized(v, inv2, alpha, vl), vl);
                sum = __riscv_vfadd_vv_f32m2(sum, normalized(v, inv3, alpha, vl), vl);
                __riscv_vse32_v_f32m2(out + (K3_SIGNED + u) * out_cells + out_cell,
                                      __riscv_vfmul_vv_f32m2(sum, window, vl), vl);
            }

            /* window already holds hann * 0.5, hence the 2 */
            const vfloat32m2_t scale = __riscv_vfmul_vf_f32m2(window, 2.0f * TEXTURE_SCALE, vl);
            float *texture_out = out + K3_BINS * out_cells + out_cell;
            __riscv_vse32_v_f32m2(texture_out,                 __riscv_vfmul_vv_f32m2(texture0, scale, vl), vl);
            __riscv_vse32_v_f32m2(texture_out + out_cells,     __riscv_vfmul_vv_f32m2(texture1, scale, vl), vl);
            __riscv_vse32_v_f32m2(texture_out + 2 * out_cells, __riscv_vfmul_vv_f32m2(texture2, scale, vl), vl);
            __riscv_vse32_v_f32m2(texture_out + 3 * out_cells, __riscv_vfmul_vv_f32m2(texture3, scale, vl), vl);
            x += (int)vl;
        }
    }
}
