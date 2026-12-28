#pragma once

// Math functions for the KCF kernels. The bare-metal (gem5) image has no <cmath> and no libm,
// so the few functions the kernels need are declared here and defined in riscv_math.cpp.
// The qemu build uses the normal <cmath>.

#ifdef RISCV_BAREMETAL

extern "C"
{
    float  sqrtf(float x);
    float  fmaf(float a, float b, float c);   // a * b + c with one rounding, like RVV vfmacc
    float  fminf(float a, float b);
    float  fmaxf(float a, float b);
    float  floorf(float x);
    float  rintf(float x);                    // nearest integer, ties to even
    double sqrt(double x);
    double sin(double x);
    double cos(double x);
}

#else

#include <cmath>

#endif
