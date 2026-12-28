#include "K1_rvv.hpp"
#include <cstddef>
#include <riscv_vector.h>
#include "rvv_loop.hpp"

namespace
{
/* clamp to 0 .. n - 1 */
inline vint32m4_t clamp_index(vint32m4_t i, int n, size_t vl)
{
    return __riscv_vmin_vx_i32m4(__riscv_vmax_vx_i32m4(i, 0, vl), n - 1, vl);
}

/* ref::k1_axis for vl output positions at once (e32m4: 16 with 128-bit registers). */
void axis_rvv(int roi_start, int roi_len, int frame_len, int out_len, ref::K1Axis &axis)
{
    const float step = (float)roi_len / (float)out_len;
    vec::for_each_m4(out_len, [&](int j, size_t vl) RVV_BODY
    {
        /* vid gives 0, 1, 2, ...: the output positions j, j + 1, ... */
        const vuint32m4_t  index = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), (uint32_t)j, vl);
        const vfloat32m4_t mid   = __riscv_vfadd_vf_f32m4(__riscv_vfcvt_f_xu_v_f32m4(index, vl), 0.5f, vl);
        const vfloat32m4_t pos   = __riscv_vfmacc_vf_f32m4(__riscv_vfmv_v_f_f32m4(-0.5f, vl), step, mid, vl);

        /* floor: cut off the fraction, and go one lower where that rounded a negative number up */
        vint32m4_t left = __riscv_vfcvt_rtz_x_f_v_i32m4(pos, vl);
        const vbool8_t above = __riscv_vmfgt_vv_f32m4_b8(__riscv_vfcvt_f_x_v_f32m4(left, vl), pos, vl);
        left = __riscv_vmerge_vvm_i32m4(left, __riscv_vsub_vx_i32m4(left, 1, vl), above, vl);
        const vfloat32m4_t frac = __riscv_vfsub_vv_f32m4(pos, __riscv_vfcvt_f_x_v_f32m4(left, vl), vl);

        /* clamp to the ROI, then to the frame */
        const vint32m4_t right = __riscv_vadd_vx_i32m4(left, 1, vl);
        const vint32m4_t i0 = clamp_index(__riscv_vadd_vx_i32m4(clamp_index(left,  roi_len, vl), roi_start, vl), frame_len, vl);
        const vint32m4_t i1 = clamp_index(__riscv_vadd_vx_i32m4(clamp_index(right, roi_len, vl), roi_start, vl), frame_len, vl);

        __riscv_vse32_v_i32m4(axis.i0 + j, i0, vl);
        __riscv_vse32_v_i32m4(axis.i1 + j, i1, vl);
        __riscv_vse32_v_f32m4(axis.frac + j, frac, vl);
    });
}

/* Picking the neighbours of every output column out of a frame row.

   An indexed load would do it, but it is slow on XiangShan gem5 (28 cycles for 8 values).
   Instead: load a piece of the row with one normal load, and pick the bytes with vrgather, which
   reorders bytes INSIDE a register.

   The output columns are split into blocks: the frame pixels of a block fit in one register
   (16 bytes with 128-bit registers), and so do its output columns. Resizing 162 to 80 pixels
   gives blocks of about 8 columns. The split is the same for every row, so it is made once. */
constexpr int PAD = 256;                         /* a block writes a whole register: room for the last one */

struct ColumnBlocks
{
    int     count;                               /* number of blocks                            */
    int     first[ref::K1_MAX_T];                /* first output column of the block            */
    int     start[ref::K1_MAX_T];                /* where its bytes start in the frame row      */
    uint8_t left[ref::K1_MAX_T + PAD];           /* per output column: position of the left and */
    uint8_t right[ref::K1_MAX_T + PAD];          /* right neighbour, counted from start         */
};

/* Bytes used of a register; at most 256, because the positions are bytes. */
inline int piece_bytes()
{
    const int bytes = (int)__riscv_vsetvlmax_e8m1();
    return bytes < PAD ? bytes : PAD;
}

void split_columns(const ref::K1Axis &axis, int row_bytes, int channels, int out_w, ColumnBlocks &blocks)
{
    const int piece = piece_bytes();
    for (int i = 0; i < ref::K1_MAX_T + PAD; i++) blocks.left[i] = blocks.right[i] = 0;

    blocks.count = 0;
    for (int x = 0; x < out_w; )
    {
        /* begin at the first pixel, or earlier if the piece would go past the end of the row */
        int start = axis.i0[x] * channels;
        const int last_start = row_bytes - (channels - 1) - piece;
        if (start > last_start) start = last_start;
        assert(start >= 0 && start + (channels - 1) + piece <= row_bytes);   /* never read outside the row */

        int n = 0;
        while (n < piece && x + n < out_w && axis.i1[x + n] * channels - start < piece)
        {
            blocks.left[x + n]  = (uint8_t)(axis.i0[x + n] * channels - start);
            blocks.right[x + n] = (uint8_t)(axis.i1[x + n] * channels - start);
            n++;
        }
        blocks.first[blocks.count] = x;
        blocks.start[blocks.count] = start;
        blocks.count++;
        x += n;                                  /* at least 1: two neighbours always fit */
    }
}

/* The four neighbours of every pixel of one output row. */
struct Neighbours
{
    uint8_t top_left[ref::K1_MAX_T + PAD], top_right[ref::K1_MAX_T + PAD];
    uint8_t bot_left[ref::K1_MAX_T + PAD], bot_right[ref::K1_MAX_T + PAD];
};

/* e8m1, always a whole register: what a block writes too much, the next block overwrites. */
void pick_neighbours(const uint8_t *top_row, const uint8_t *bot_row, const ColumnBlocks &blocks, Neighbours &to)
{
    const size_t vl = piece_bytes();
    for (int b = 0; b < blocks.count; b++)
    {
        const int x = blocks.first[b];
        const vuint8m1_t left  = __riscv_vle8_v_u8m1(blocks.left + x, vl);
        const vuint8m1_t right = __riscv_vle8_v_u8m1(blocks.right + x, vl);
        const vuint8m1_t top   = __riscv_vle8_v_u8m1(top_row + blocks.start[b], vl);
        const vuint8m1_t bot   = __riscv_vle8_v_u8m1(bot_row + blocks.start[b], vl);
        __riscv_vse8_v_u8m1(to.top_left + x,  __riscv_vrgather_vv_u8m1(top, left, vl), vl);
        __riscv_vse8_v_u8m1(to.top_right + x, __riscv_vrgather_vv_u8m1(top, right, vl), vl);
        __riscv_vse8_v_u8m1(to.bot_left + x,  __riscv_vrgather_vv_u8m1(bot, left, vl), vl);
        __riscv_vse8_v_u8m1(to.bot_right + x, __riscv_vrgather_vv_u8m1(bot, right, vl), vl);
    }
}

/* vl bytes to floats, in two steps: byte to 32-bit integer (vzext), integer to float (vfcvt).
   vfwcvt would do the last step from 16 bits, but gave wrong numbers on our XiangShan gem5. */
inline vfloat32m4_t to_float(const uint8_t *from, size_t vl)
{
    return __riscv_vfcvt_f_xu_v_f32m4(__riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(from, vl), vl), vl);
}

/* a + f * (b - a) */
inline vfloat32m4_t blend(vfloat32m4_t a, vfloat32m4_t b, vfloat32m4_t f, size_t vl)
{
    return __riscv_vfmacc_vv_f32m4(a, f, __riscv_vfsub_vv_f32m4(b, a, vl), vl);
}
}  // namespace

template <ImageType Type>
void vec::k1_resize_rvv(const Image<uint8_t, Type>& in, ref::K1Roi roi, int out_w, int out_h, float *out)
{
    assert(roi.w > 0 && roi.h > 0);
    assert(out_w > 0 && out_w <= ref::K1_MAX_T && out_h > 0 && out_h <= ref::K1_MAX_T);
    constexpr int CHANNELS = (Type == ImageType::GRAY) ? 1 : 3;

    const int row_bytes = in.Width() * CHANNELS;
    if (row_bytes < piece_bytes() + CHANNELS)    /* a frame row does not fill a register */
    {
        ref::k1_resize_scalar(in, roi, out_w, out_h, out);
        return;
    }

    ref::K1Axis cols, rows;
    axis_rvv(roi.x, roi.w, in.Width(), out_w, cols);
    axis_rvv(roi.y, roi.h, in.Height(), out_h, rows);
    static ColumnBlocks blocks;                  /* static: the bare-metal stack is small */
    static Neighbours   neighbours;
    split_columns(cols, row_bytes, CHANNELS, out_w, blocks);

    for (int c = 0; c < CHANNELS; c++)
    {
        float *plane = out + c * out_w * out_h;
        for (int y = 0; y < out_h; y++)
        {
            /* First all the byte work of the row, then all the float work: the element size
               changes only twice per row. */
            pick_neighbours(in.GetPtr(0, rows.i0[y]) + c, in.GetPtr(0, rows.i1[y]) + c, blocks, neighbours);

            const float fy = rows.frac[y];
            float *to = plane + y * out_w;
            for_each_m4(out_w, [&](int x, size_t vl) RVV_BODY
            {
                const vfloat32m4_t fx  = __riscv_vle32_v_f32m4(cols.frac + x, vl);
                const vfloat32m4_t top = blend(to_float(neighbours.top_left + x, vl), to_float(neighbours.top_right + x, vl), fx, vl);
                const vfloat32m4_t bot = blend(to_float(neighbours.bot_left + x, vl), to_float(neighbours.bot_right + x, vl), fx, vl);
                __riscv_vse32_v_f32m4(to + x, __riscv_vfmacc_vf_f32m4(top, fy, __riscv_vfsub_vv_f32m4(bot, top, vl), vl), vl);
            });
        }
    }
}

template void vec::k1_resize_rvv(const Image<uint8_t, ImageType::GRAY>&, ref::K1Roi, int, int, float *);
template void vec::k1_resize_rvv(const Image<uint8_t, ImageType::RGB>&, ref::K1Roi, int, int, float *);
