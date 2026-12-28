#ifndef K3_RVV_H_
#define K3_RVV_H_

#include "K3_scalar.hpp"   // K3_CELL, K3_BINS, k3_work_size

/* K3, RVV version: orientation histograms with bilinear voting.
   Same inputs, outputs, scratch size and limits as ref::k3_histogram_scalar. The votes are added
   in another order, so the last bits can differ. Extra limit: w <= 1024. */
namespace vec
{
    void k3_histogram_rvv(const float *mag, const uint8_t *bin, int w, int h, float *hist, float *work);
}

#endif  // K3_RVV_H_
