#ifndef K4_RVV_H_
#define K4_RVV_H_

#include "K4_scalar.hpp"   // K4_FEATURES, K4_BLOCKS

/* K4, RVV version: block normalization, reduction to 31 features and Hann window.
   Same inputs, outputs and limits as ref::k4_normalize_hann_scalar. The last bits can differ:
   the four cells of a block are added in one fixed order here. */
namespace vec
{
    void k4_normalize_hann_rvv(const float *hist, const float *hann, int grid_w, int grid_h,
                               float alpha, float *out, float *work);
}

#endif  // K4_RVV_H_
