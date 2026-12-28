#include "K3_rvv.hpp"
#include "riscv_port.hpp"   // assert
#include <cstddef>
#include <riscv_vector.h>

/* The difficulty: a pixel votes for a bin that depends on the data, so the addresses are only
   known at run time (indexed loads and stores), and two pixels in one vector must never write to
   the same address, or one vote would be lost.

   1. No conflicts. One vector holds the pixels at the SAME position px in neighbouring cells.
      They vote for different columns, so their addresses always differ, whatever the bins are.

   2. Fewer indexed accesses. The 4 pixel rows between two cell centres vote for the same two
      rows of cells, the upper and the lower one. These two sums are stored next to each other
      ("pair"), so one 64-bit access moves both: 4 votes per pixel need 2 accesses instead of 4.
          band 0: pixel rows -2 .. 1, votes for cell rows -1 (outside, dropped) and 0
          band 1: pixel rows  2 .. 5, votes for cell rows  0 and 1, and so on
      The scratch memory then holds one band only, about 4 KB, and stays in the first cache. */
namespace
{
constexpr int CELL = ref::K3_CELL;
constexpr int PAIR = 2;                                          /* floats per pair: upper, lower */

/* weight of the closer end, for the 4 pixels between two cell centres; the other end gets the rest */
const float UPPER[CELL] = { 0.875f, 0.625f, 0.375f, 0.125f };    /* pixel row in the band         */
const float LEFT[CELL]  = { 0.375f, 0.125f, 0.875f, 0.625f };    /* pixel column px in the cell   */

/* two floats as one 64-bit number, the first one in the lower half (= at the lower address) */
inline uint64_t as_pair(float upper, float lower)
{
    union { float f[PAIR]; uint64_t bits; } pair;
    pair.f[0] = upper;
    pair.f[1] = lower;
    return pair.bits;
}

/* pair[at] += votes * (upper weight, lower weight) */
inline void add_votes(uint64_t *base, vuint16m1_t at, vfloat32m4_t votes, uint64_t weights, size_t vl)
{
    const vfloat32m4_t w = __riscv_vreinterpret_v_u32m4_f32m4(
        __riscv_vreinterpret_v_u64m4_u32m4(__riscv_vmv_v_x_u64m4(weights, vl)));
    vfloat32m4_t sums = __riscv_vreinterpret_v_u32m4_f32m4(
        __riscv_vreinterpret_v_u64m4_u32m4(__riscv_vluxei16_v_u64m4(base, at, vl)));
    sums = __riscv_vfmacc_vv_f32m4(sums, votes, w, PAIR * vl);
    __riscv_vsuxei16_v_u64m4(base, at, __riscv_vreinterpret_v_u32m4_u64m4(
        __riscv_vreinterpret_v_f32m4_u32m4(sums)), vl);
}

/* All votes of one pixel row. pairs: 18 bins of row_pairs pairs each. */
void vote_row(const float *mag, const uint8_t *bin, int grid_w, float upper, uint64_t *pairs, int row_pairs)
{
    for (int gx = 0; gx < grid_w; )
    {
        /* vl cells. A 64-bit pair in m4 goes with a float in m2, a 16-bit offset in m1 and a byte
           in mf2 (half a register): 8 elements each with 128-bit registers. */
        const size_t vl = __riscv_vsetvl_e64m4(grid_w - gx);
        const vuint16m1_t column = __riscv_vsll_vx_u16m1(
            __riscv_vadd_vx_u16m1(__riscv_vid_v_u16m1(vl), (uint16_t)gx, vl), 3, vl);     /* in bytes */

        for (int px = 0; px < CELL; px++)
        {
            /* strided load: every 4th pixel, that is pixel px of each cell */
            const vuint32m2_t m = __riscv_vreinterpret_v_f32m2_u32m2(
                __riscv_vlse32_v_f32m2(mag + gx * CELL + px, CELL * sizeof(float), vl));
            const vuint16m1_t b = __riscv_vzext_vf2_u16m1(
                __riscv_vlse8_v_u8mf2(bin + gx * CELL + px, CELL, vl), vl);

            /* (m, m) for every pixel: m + m * 0xFFFFFFFF = m * 2^32 + m, as 64-bit integers */
            vuint64m4_t twice = __riscv_vwaddu_vv_u64m4(m, m, vl);
            twice = __riscv_vwmaccu_vx_u64m4(twice, 0xFFFFFFFFu, m, vl);
            const vfloat32m4_t votes = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vreinterpret_v_u64m4_u32m4(twice));

            /* byte address = bin * row length + column */
            const vuint16m1_t at = __riscv_vmadd_vx_u16m1(b, (uint16_t)(row_pairs * sizeof(uint64_t)), column, vl);

            /* The scratch rows have one extra column on each side: column gx there is cell gx - 1.
               The first two pixels of a cell lie left of its centre, so they vote for cells
               gx - 1 and gx, the last two for gx and gx + 1. The left votes must be stored before
               the right ones are loaded: both can touch the same pair. */
            uint64_t   *left  = pairs + (px < CELL / 2 ? 0 : 1);
            const float w     = LEFT[px];
            add_votes(left,     at, votes, as_pair(upper * w, (1.0f - upper) * w), vl);
            add_votes(left + 1, at, votes, as_pair(upper * (1.0f - w), (1.0f - upper) * (1.0f - w)), vl);
        }
        gx += (int)vl;
    }
}

/* The upper sums are complete: write them to row gy of hist (if it exists). Then the lower sums
   become the upper sums of the next band. */
void finish_band(uint64_t *pairs, int row_pairs, int gy, int grid_w, int cells, float *hist)
{
    constexpr int UNSIGNED = ref::K3_UNSIGNED;
    for (int k = 0; k < UNSIGNED; k++)
    {
        for (int gx = 0; gx < grid_w; )
        {
            const size_t vl = __riscv_vsetvl_e64m4(grid_w - gx);
            uint64_t *pa = pairs + k * row_pairs + 1 + gx;
            uint64_t *pb = pairs + (k + UNSIGNED) * row_pairs + 1 + gx;
            const vuint64m4_t a = __riscv_vle64_v_u64m4(pa, vl);
            const vuint64m4_t b = __riscv_vle64_v_u64m4(pb, vl);
            if (gy >= 0)
            {
                /* narrowing: keep the low 32 bits, the upper sum */
                const vfloat32m2_t fa = __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vncvt_x_x_w_u32m2(a, vl));
                const vfloat32m2_t fb = __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vncvt_x_x_w_u32m2(b, vl));
                float *to = hist + k * cells + gy * grid_w + gx;
                __riscv_vse32_v_f32m2(to, __riscv_vfadd_vv_f32m2(fa, fb, vl), vl);     /* unsigned bin */
                __riscv_vse32_v_f32m2(to + UNSIGNED * cells, fa, vl);                  /* signed bins  */
                __riscv_vse32_v_f32m2(to + 2 * UNSIGNED * cells, fb, vl);
            }
            __riscv_vse64_v_u64m4(pa, __riscv_vsrl_vx_u64m4(a, 32, vl), vl);
            __riscv_vse64_v_u64m4(pb, __riscv_vsrl_vx_u64m4(b, 32, vl), vl);
            gx += (int)vl;
        }
    }
}
}  // namespace

void vec::k3_histogram_rvv(const float *mag, const uint8_t *bin, int w, int h, float *hist, float *work)
{
    const int grid_w = w / CELL, grid_h = h / CELL;
    const int cells  = grid_w * grid_h;
    const int row_pairs = grid_w + 2;
    assert(w <= 1024);                           /* the 16-bit byte addresses must not overflow */

    /* 64-bit accesses want addresses that are a multiple of 8; work may start 4 bytes off. The
       scratch size asked from the caller (made for the scalar version) is large enough for that. */
    uint64_t *pairs = (uint64_t *)(((uintptr_t)work + 7) & ~(uintptr_t)7);
    for (int i = 0; i < ref::K3_SIGNED * row_pairs; )
    {
        const size_t vl = __riscv_vsetvl_e64m8(ref::K3_SIGNED * row_pairs - i);
        __riscv_vse64_v_u64m8(pairs + i, __riscv_vmv_v_x_u64m8(0, vl), vl);
        i += (int)vl;
    }

    for (int band = 0; band <= grid_h; band++)
    {
        for (int k = 0; k < CELL; k++)
        {
            const int y = band * CELL - CELL / 2 + k;
            if (y < 0 || y >= grid_h * CELL) continue;
            vote_row(mag + y * w, bin + y * w, grid_w, UPPER[k], pairs, row_pairs);
        }
        finish_band(pairs, row_pairs, band - 1, grid_w, cells, hist);
    }
}
