#include "K3_rvv.hpp"
#include <cstddef>
#include <riscv_vector.h>
#include "rvv_loop.hpp"

/* The difficulty: a pixel votes for a bin that depends on the data, so where to write is only
   known at run time. Taking many pixels in one vector needs indexed loads and stores; that was
   8 times slower than the scalar code on XiangShan gem5, which handles them one by one.

   So here a vector holds the votes of ONE pixel, not of many pixels:

   1. Two votes at once. The left and right cell a pixel votes for are next to each other in
      memory. A vector of 2 floats updates both with one normal load, one multiply-add and one
      store. The bin only moves the start address.

   2. Bands. The 4 pixel rows between two cell centres vote for the same two rows of cells, the
      upper and the lower one.
          band 0: pixel rows -2 .. 1, votes for cell rows -1 (outside, dropped) and 0
          band 1: pixel rows  2 .. 5, votes for cell rows  0 and 1, and so on
      The scratch memory holds only these two rows, a few KB, and stays in the first cache. */
namespace
{
constexpr int CELL = ref::K3_CELL;
constexpr int VOTES = 2;                                         /* floats per vector: left, right */

/* weight of one end, for the 4 pixels between two cell centres; the other end gets the rest */
const float UPPER[CELL] = { 0.875f, 0.625f, 0.375f, 0.125f };    /* pixel row in the band         */
const float LEFT[CELL]  = { 0.375f, 0.125f, 0.875f, 0.625f };    /* pixel column px in the cell   */

inline vfloat32m1_t load(const float *from) { return __riscv_vle32_v_f32m1(from, VOTES); }
inline void store(float *to, vfloat32m1_t v) { __riscv_vse32_v_f32m1(to, v, VOTES); }

/* sums + m * weights */
inline vfloat32m1_t add(vfloat32m1_t sums, float m, vfloat32m1_t weights)
{
    return __riscv_vfmacc_vf_f32m1(sums, m, weights, VOTES);
}

/* All votes of one pixel row. up and low: 18 bins of row_len cells each. */
void vote_row(const float *mag, const uint8_t *bin, int grid_w, float upper, float *up, float *low, int row_len)
{
    for (int px = 0; px < CELL; px++)
    {
        const float l = LEFT[px];
        const float up_weights[VOTES]  = { upper * l, upper * (1.0f - l) };
        const float low_weights[VOTES] = { (1.0f - upper) * l, (1.0f - upper) * (1.0f - l) };
        const vfloat32m1_t wu = __riscv_vle32_v_f32m1(up_weights, VOTES);
        const vfloat32m1_t wl = __riscv_vle32_v_f32m1(low_weights, VOTES);

        /* The rows have one extra cell on each side: cell gx is at gx + 1. The first two pixels of
           a cell lie left of its centre and vote for cells gx - 1 and gx, the others for gx and
           gx + 1. */
        const int left = px < CELL / 2 ? 0 : 1;

        /* First the even cells, then the odd ones. Neighbouring cells share a vote address when
           their bins are equal; cells two apart never do. So 4 of them can be loaded together,
           before any is stored, and the slow loads of 4 pixels overlap in time. */
        for (int first = 0; first < 2; first++)
        {
            const float   *m = mag + px;
            const uint8_t *b = bin + px;
            int gx = first;
            for (; gx + 6 < grid_w; gx += 8)
            {
                const int g0 = gx * CELL, g1 = g0 + 2 * CELL, g2 = g0 + 4 * CELL, g3 = g0 + 6 * CELL;
                const int a0 = b[g0] * row_len + left + gx;
                const int a1 = b[g1] * row_len + left + gx + 2;
                const int a2 = b[g2] * row_len + left + gx + 4;
                const int a3 = b[g3] * row_len + left + gx + 6;
                vfloat32m1_t u0 = load(up + a0),  u1 = load(up + a1),  u2 = load(up + a2),  u3 = load(up + a3);
                vfloat32m1_t l0 = load(low + a0), l1 = load(low + a1), l2 = load(low + a2), l3 = load(low + a3);
                u0 = add(u0, m[g0], wu); u1 = add(u1, m[g1], wu); u2 = add(u2, m[g2], wu); u3 = add(u3, m[g3], wu);
                l0 = add(l0, m[g0], wl); l1 = add(l1, m[g1], wl); l2 = add(l2, m[g2], wl); l3 = add(l3, m[g3], wl);
                store(up + a0, u0);  store(up + a1, u1);  store(up + a2, u2);  store(up + a3, u3);
                store(low + a0, l0); store(low + a1, l1); store(low + a2, l2); store(low + a3, l3);
            }
            for (; gx < grid_w; gx += 2)                 /* the rest, one by one */
            {
                const int g = gx * CELL;
                const int a = b[g] * row_len + left + gx;
                store(up + a,  add(load(up + a),  m[g], wu));
                store(low + a, add(load(low + a), m[g], wl));
            }
        }
    }
}

/* The upper row is complete: write it to row gy of hist, and clear it for its next use. */
void finish_row(float *up, int row_len, int gy, int grid_w, int cells, float *hist)
{
    constexpr int UNSIGNED = ref::K3_UNSIGNED;
    if (gy >= 0)
    {
        /* 16 cells at a time with 128-bit registers, all bins for them */
        vec::for_each_m4(grid_w, [&](int gx, size_t vl) RVV_BODY
        {
            for (int k = 0; k < UNSIGNED; k++)
            {
                const vfloat32m4_t a = __riscv_vle32_v_f32m4(up + k * row_len + 1 + gx, vl);
                const vfloat32m4_t b = __riscv_vle32_v_f32m4(up + (k + UNSIGNED) * row_len + 1 + gx, vl);
                float *to = hist + k * cells + gy * grid_w + gx;
                __riscv_vse32_v_f32m4(to, __riscv_vfadd_vv_f32m4(a, b, vl), vl);       /* unsigned bin */
                __riscv_vse32_v_f32m4(to + UNSIGNED * cells, a, vl);                   /* signed bins  */
                __riscv_vse32_v_f32m4(to + 2 * UNSIGNED * cells, b, vl);
            }
        });
    }
    vec::for_each_m4(ref::K3_SIGNED * row_len, [&](int i, size_t vl) RVV_BODY
    {
        __riscv_vse32_v_f32m4(up + i, __riscv_vfmv_v_f_f32m4(0.0f, vl), vl);
    });
}
}  // namespace

void vec::k3_histogram_rvv(const float *mag, const uint8_t *bin, int w, int h, float *hist, float *work)
{
    const int grid_w = w / CELL, grid_h = h / CELL;
    const int cells  = grid_w * grid_h;
    const int row_len = grid_w + 2;

    /* Two rows of cells, 18 bins each. The scratch size asked from the caller (made for the
       scalar version) has room for at least three. */
    float *up  = work;
    float *low = work + ref::K3_SIGNED * row_len;
    finish_row(up, row_len, -1, grid_w, cells, hist);            /* only clears */
    finish_row(low, row_len, -1, grid_w, cells, hist);

    for (int band = 0; band <= grid_h; band++)
    {
        for (int k = 0; k < CELL; k++)
        {
            const int y = band * CELL - CELL / 2 + k;
            if (y < 0 || y >= grid_h * CELL) continue;
            vote_row(mag + y * w, bin + y * w, grid_w, UPPER[k], up, low, row_len);
        }
        finish_row(up, row_len, band - 1, grid_w, cells, hist);

        /* the lower row of this band is the upper row of the next one */
        float *cleared = up;
        up  = low;
        low = cleared;
    }
}
