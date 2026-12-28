#ifndef K2_SCALAR_H_
#define K2_SCALAR_H_

#include <cstdint>

/* K2: image gradients.
   Method: central differences, L2 magnitude, and orientation quantization by maximum projection
   on 9 directions (no atan2). */
namespace ref
{
    constexpr int K2_DIRECTIONS  = 9;                    /* 0, 20, ..., 160 degrees            */
    constexpr int K2_SIGNED_BINS = 2 * K2_DIRECTIONS;    /* with the opposite ones: 0 .. 340   */

    extern const float K2_COS[K2_DIRECTIONS];            /* cos and sin of k * 20 degrees      */
    extern const float K2_SIN[K2_DIRECTIONS];

    /* bin of one gradient, 0..17: the direction (bin * 20 degrees) closest to (gx, gy) */
    int  k2_orientation_bin(float gx, float gy);

    /* What: for every pixel, how strong the edge is (mag) and where it points (bin).
       Why:  HOG describes the target by its edges, which survive lighting changes.
       in:   K1 output, w * h floats per channel, planar, channels = 1 or 3.
       mag:  w * h floats, same unit as the pixels.
       bin:  w * h bytes, 0..17.
       With 3 channels the strongest one is used (the first one on a tie).
       Limit: the outer 1-pixel ring has no neighbour on one side: mag = 0 and bin = 0 there. */
    void k2_gradient_scalar(const float *in, int w, int h, int channels, float *mag, uint8_t *bin);

}  // namespace ref

#endif  // K2_SCALAR_H_
