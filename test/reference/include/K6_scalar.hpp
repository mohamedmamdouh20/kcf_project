#ifndef K6_SCALAR_H_
#define K6_SCALAR_H_

/* K6: position of the target in the response map.
   Method: argmax reduction with parabolic sub-pixel interpolation. */
namespace ref
{
    typedef struct {
        float dx, dy;                /* shift of the target, in cells, with a fraction */
        float value;                 /* largest response: how sure the tracker is      */
    } K6Peak;

    /* What: find the highest response and turn its index into a shift.
       Why:  that shift is how far the target moved since the last frame.
       response: K5 output, rows * cols floats; shift (0, 0) at index 0, negative shifts wrapped.
       On equal maxima the first one, row by row, wins.
       Multiply dx, dy by the cell size and the resize step to get frame pixels. */
    K6Peak k6_peak_scalar(const float *response, int rows, int cols);

    /* Second half of K6: from the index of the maximum to a shift with a fraction. A handful of
       operations, so the RVV version calls it too. */
    K6Peak k6_refine_peak(const float *response, int rows, int cols, int best);

}  // namespace ref

#endif  // K6_SCALAR_H_
