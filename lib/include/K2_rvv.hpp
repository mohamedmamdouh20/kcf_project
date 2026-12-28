#ifndef K2_RVV_H_
#define K2_RVV_H_

#include "K2_scalar.hpp"   // K2_COS, K2_SIN, K2_DIRECTIONS

/* K2, RVV version: central differences and maximum-projection orientation bins.
   Same inputs, outputs and limits as ref::k2_gradient_scalar, and the same bits. */
namespace vec
{
    void k2_gradient_rvv(const float *in, int w, int h, int channels, float *mag, uint8_t *bin);
}

#endif  // K2_RVV_H_
