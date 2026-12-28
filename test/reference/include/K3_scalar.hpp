#ifndef K3_SCALAR_H_
#define K3_SCALAR_H_

#include <cstdint>

/* K3: orientation histograms.
   Method: FHOG histogram with bilinear spatial voting, 18 signed + 9 unsigned bins. */
namespace ref
{
    constexpr int K3_CELL     = 4;                       /* a cell is 4 x 4 pixels             */
    constexpr int K3_UNSIGNED = 9;                       /* bins that ignore the edge's sign   */
    constexpr int K3_SIGNED   = 18;                      /* bins that keep it                  */
    constexpr int K3_BINS     = K3_UNSIGNED + K3_SIGNED; /* 27                                 */

    /* floats of scratch memory k3_histogram_scalar needs for a grid of grid_w x grid_h cells */
    constexpr int k3_work_size(int grid_w, int grid_h) { return (grid_w + 2) * (grid_h + 2) * K3_SIGNED; }

    /* What: for every 4 x 4 cell, add up the edge strength per direction.
       Why:  a cell summary does not change when the target moves by a pixel or two.
       mag, bin: K2 output, w * h values each.
       hist: 27 planes of (w / 4) * (h / 4) cells, planar: hist[b * cells + cell].
             b = 0..8 unsigned, b = 9..26 signed (9 + bin).
       work: scratch, k3_work_size(w / 4, h / 4) floats, from the caller.
       Limit: w and h >= 4; pixels right of or below the last whole cell are not used. */
    void k3_histogram_scalar(const float *mag, const uint8_t *bin, int w, int h, float *hist, float *work);

}  // namespace ref

#endif  // K3_SCALAR_H_
