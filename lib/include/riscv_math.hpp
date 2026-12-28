#pragma once

// Math functions for the KCF kernels. The bare-metal (gem5) image has no <cmath> and no libm,
// so the few functions the kernels need are here and in riscv_math.cpp. Those that are one
// instruction are inline: a function call for each one would make the scalar kernels slower than
// they are, and the speedup of the RVV versions would look better than it is.
// The qemu build uses the normal <cmath>.

#ifdef RISCV_BAREMETAL

extern "C"
{
    inline float sqrtf(float x) { float r; asm("fsqrt.s %0, %1" : "=f"(r) : "f"(x)); return r; }
    // a * b + c with one rounding, like RVV vfmacc
    inline float fmaf(float a, float b, float c) { float r; asm("fmadd.s %0, %1, %2, %3" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
    inline float fminf(float a, float b) { float r; asm("fmin.s %0, %1, %2" : "=f"(r) : "f"(a), "f"(b)); return r; }
    inline float fmaxf(float a, float b) { float r; asm("fmax.s %0, %1, %2" : "=f"(r) : "f"(a), "f"(b)); return r; }

    // From 2^23 on, a float has no fraction bits left: it already is an integer.
    inline float floorf(float x)
    {
        if (!(x > -8388608.0f && x < 8388608.0f)) return x;
        int i;
        asm("fcvt.w.s %0, %1, rdn" : "=r"(i) : "f"(x));   // rdn = round down
        return (float)i;
    }
    inline float rintf(float x)
    {
        if (!(x > -8388608.0f && x < 8388608.0f)) return x;
        int i;
        asm("fcvt.w.s %0, %1, rne" : "=r"(i) : "f"(x));   // rne = nearest, ties to even
        return (float)i;
    }

    double sqrt(double x);
    double sin(double x);
    double cos(double x);
}

#else

#include <cmath>

#endif
