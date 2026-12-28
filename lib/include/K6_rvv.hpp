#ifndef K6_RVV_H_
#define K6_RVV_H_

#include "K6_scalar.hpp"   // K6Peak

/* K6, RVV version: argmax reduction. Same inputs and same result, bit for bit, as
   ref::k6_peak_scalar; on equal maxima the first one, row by row, wins here too. */
namespace vec
{
    ref::K6Peak k6_peak_rvv(const float *response, int rows, int cols);
}

#endif  // K6_RVV_H_
