#ifndef K4_SCALAR_H_
#define K4_SCALAR_H_

#include "K3_scalar.hpp"

/* K4: histogram normalization and Hann window.
   Method: overlapping-block L2 normalization with truncation, analytic feature reduction
   (4 x 27 = 108 values to 31), Hann windowing. */
namespace ref
{
    constexpr int   K4_BLOCKS   = 4;                                   /* blocks around a cell  */
    constexpr int   K4_FEATURES = K3_SIGNED + K3_UNSIGNED + K4_BLOCKS; /* 31 per cell           */
    constexpr float K4_ALPHA    = 0.2f;                                /* usual truncation      */

    /* 2-D Hann window: rows * cols weights, 0 on the edges and 1 in the middle. Called once.
       Limit: rows and cols >= 2. */
    void k4_make_hann(int rows, int cols, float *hann);

    /* What: make the histograms independent of contrast, shorten them, and fade out the borders.
       Why:  lighting changes scale all gradients; and the FFT treats the patch as periodic, so
             without the fade its borders would look like strong false edges.
       hist: K3 output, 27 planes of grid_w * grid_h cells.
       hann: (grid_h - 2) * (grid_w - 2) weights from k4_make_hann.
       alpha: normalized values above it are cut to it, so one strong edge cannot dominate.
       out:  31 planes of (grid_h - 2) * (grid_w - 2) cells, planar:
             0..17 signed bins, 18..26 unsigned bins, 27..30 texture energy (one per block).
       work: scratch, grid_w * grid_h floats, from the caller.
       Limit: grid_w and grid_h >= 3; the outer ring of cells has no full block and is dropped. */
    void k4_normalize_hann_scalar(const float *hist, const float *hann, int grid_w, int grid_h,
                                  float alpha, float *out, float *work);

}  // namespace ref

#endif  // K4_SCALAR_H_
