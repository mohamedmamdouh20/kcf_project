#ifndef RVV_LOOP_H_
#define RVV_LOOP_H_

#include <cstddef>
#include <riscv_vector.h>

/* Loops over n floats in vector-sized pieces: body(i, vl) handles elements i .. i + vl - 1.

   vsetvl tells the processor how many elements a vector holds. The textbook RVV loop runs it in
   every round. Measured on XiangShan gem5, each vsetvl costs about 14 cycles, as much as many
   vector additions. So here the length is set once for all the full vectors, and once more for
   the rest. For the same reason a body must keep one element size (32 bits) all the time.

   m2, m4, m8 = how many registers work together: 8, 16 or 32 floats with 128-bit registers. */

#ifdef __GNUC__
#define RVV_BODY __attribute__((always_inline))   /* no function call per piece */
#else
#define RVV_BODY
#endif

namespace vec
{
#define KCF_DEFINE_LOOP(name, setvl, setvlmax)                                                  \
    template <typename Body>                                                                    \
    inline RVV_BODY void name(int n, Body &&body)                                               \
    {                                                                                           \
        const size_t full = setvlmax();                                                         \
        int i = 0;                                                                              \
        for (; i + (int)full <= n; i += (int)full) body(i, full);                               \
        if (i < n) body(i, setvl(n - i));                                                       \
    }

    KCF_DEFINE_LOOP(for_each_m2, __riscv_vsetvl_e32m2, __riscv_vsetvlmax_e32m2)
    KCF_DEFINE_LOOP(for_each_m4, __riscv_vsetvl_e32m4, __riscv_vsetvlmax_e32m4)
    KCF_DEFINE_LOOP(for_each_m8, __riscv_vsetvl_e32m8, __riscv_vsetvlmax_e32m8)
#undef KCF_DEFINE_LOOP
}

#endif  // RVV_LOOP_H_
