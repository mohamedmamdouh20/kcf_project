#ifndef K1_RVV_H_
#define K1_RVV_H_

#include "K1_scalar.hpp"   // K1Roi, K1_MAX_T

/* K1, RVV version: bilinear resize with replicate border.
   Same inputs and outputs as ref::k1_resize_scalar, and the same bits.
   Extra limit: a frame row is at most 65536 bytes (the pixel offsets are 16-bit numbers). */
namespace vec
{
    template <ImageType Type>
    void k1_resize_rvv(const Image<uint8_t, Type>& in, ref::K1Roi roi, int out_w, int out_h, float *out);
}

#endif  // K1_RVV_H_
