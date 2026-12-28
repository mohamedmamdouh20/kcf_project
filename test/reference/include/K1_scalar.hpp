#ifndef K1_SCALAR_H_
#define K1_SCALAR_H_

#include <cstdint>
#include "image.hpp"

/* K1: ROI extraction and resize.
   Method: separable bilinear interpolation with replicate-border padding. */
namespace ref
{
    constexpr int K1_MAX_T = 256;        /* largest template side, in pixels */

    typedef struct {
        int x, y;                        /* top-left corner in the frame; may be outside it */
        int w, h;                        /* size in frame pixels                            */
    } K1Roi;

    /* One axis (columns or rows) of the resize: where every output pixel reads from. */
    typedef struct {
        int   i0[K1_MAX_T];              /* frame index of the left  / top    neighbour     */
        int   i1[K1_MAX_T];              /* frame index of the right / bottom neighbour     */
        float frac[K1_MAX_T];            /* weight of i1, in [0, 1); i0 has 1 - frac        */
    } K1Axis;

    void k1_axis(int roi_start, int roi_len, int frame_len, int out_len, K1Axis &axis);

    /* What: cut the window roi out of the frame and resize it to out_w x out_h.
       Why:  the tracker needs a patch of fixed size, whatever the size of the target.
       in:   GRAY (1 channel) or RGB (3 interleaved channels), 0..255.
       out:  out_w * out_h floats per channel, planar: out[c * out_w * out_h + y * out_w + x],
             still in 0..255 (not rounded to integers).
       Limit: out_w and out_h <= K1_MAX_T. Pixels outside the frame repeat the nearest edge. */
    template <ImageType Type>
    void k1_resize_scalar(const Image<uint8_t, Type>& in, K1Roi roi, int out_w, int out_h, float *out);

}  // namespace ref

#endif  // K1_SCALAR_H_
