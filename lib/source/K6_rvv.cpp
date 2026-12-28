#include "K6_rvv.hpp"
#include <cstddef>
#include <riscv_vector.h>

ref::K6Peak vec::k6_peak_rvv(const float *response, int rows, int cols)
{
    const int n = rows * cols;

    /* Pass 1: the largest value. e32m8 = 8 registers together, 32 floats at 128 bits per
       register. vfredmax reduces them to one value and carries it on to the next round. */
    vfloat32m1_t largest = __riscv_vfmv_s_f_f32m1(response[0], 1);
    for (int i = 0; i < n; )
    {
        const size_t vl = __riscv_vsetvl_e32m8(n - i);
        largest = __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vle32_v_f32m8(response + i, vl), largest, vl);
        i += (int)vl;
    }
    const float value = __riscv_vfmv_f_s_f32m1_f32(largest);

    /* Pass 2: the first place that holds it. vmfeq marks equal elements, vfirst gives the
       position of the first mark, or -1. The search stops as soon as it is found. */
    int best = 0;
    for (int i = 0; i < n; )
    {
        const size_t   vl    = __riscv_vsetvl_e32m8(n - i);
        const vbool4_t equal = __riscv_vmfeq_vf_f32m8_b4(__riscv_vle32_v_f32m8(response + i, vl), value, vl);
        const long     first = __riscv_vfirst_m_b4(equal, vl);
        if (first >= 0) { best = i + (int)first; break; }
        i += (int)vl;
    }

    /* Only a few numbers are left to compute, so this part stays scalar. */
    return ref::k6_refine_peak(response, rows, cols, best);
}
