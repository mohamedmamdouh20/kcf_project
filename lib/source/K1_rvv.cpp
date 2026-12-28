#include "K1_rvv.hpp"
#include <cstddef>
#include <riscv_vector.h>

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
    for (int j = 0; j < out_len; )
    {
        const size_t vl = __riscv_vsetvl_e32m4(out_len - j);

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
        j += (int)vl;
    }
}

/* Picking the neighbours of every output column out of a frame row.

   An indexed load would do it, but it handles one element at a time in the processor and was
   slower than the scalar code on XiangShan gem5. Instead: load a short piece of the row with one
   normal load, and pick the bytes with vrgather, which reorders bytes INSIDE a register.

   The output columns are split into blocks. All the frame pixels of a block fit in one vector
   register (16 bytes with 128-bit registers), and a block has at most as many columns as two
   registers hold floats (e32m2: 8). Resizing 162 to 80 pixels gives blocks of about 7 columns.
   The split is the same for every row, so it is made once. */
struct ColumnBlocks
{
    int     count;                               /* number of blocks                            */
    int     first[ref::K1_MAX_T];                /* first output column of the block            */
    int     columns[ref::K1_MAX_T];              /* output columns in the block                 */
    int     start[ref::K1_MAX_T];                /* where its bytes start in the frame row      */
    int     bytes[ref::K1_MAX_T];                /* how many to load; never past the last pixel */
    uint8_t left[ref::K1_MAX_T];                 /* per output column: position of the left and */
    uint8_t right[ref::K1_MAX_T];                /* right neighbour, counted from start         */
};

void split_columns(const ref::K1Axis &axis, int channels, int out_w, ColumnBlocks &blocks)
{
    const int most_columns = (int)__riscv_vsetvlmax_e32m2();
    const int register_bytes = (int)__riscv_vsetvlmax_e8m1();
    const int most_bytes = register_bytes < 256 ? register_bytes : 256;     /* positions are bytes */

    blocks.count = 0;
    for (int x = 0; x < out_w; )
    {
        const int b = blocks.count++;
        const int start = axis.i0[x] * channels;
        int n = 0;
        while (n < most_columns && x + n < out_w && axis.i1[x + n] * channels - start < most_bytes)
        {
            blocks.left[x + n]  = (uint8_t)(axis.i0[x + n] * channels - start);
            blocks.right[x + n] = (uint8_t)(axis.i1[x + n] * channels - start);
            n++;
        }
        blocks.first[b]   = x;
        blocks.columns[b] = n;                   /* at least 1: two neighbours always fit */
        blocks.start[b]   = start;
        blocks.bytes[b]   = blocks.right[x + n - 1] + 1;
        x += n;
    }
}

/* left + f * (right - left) for the vl columns of one block, all in one frame row.
   The bytes grow to 16 bits and then to floats, so the group grows from half a register (mf2)
   to one (m1) to two (m2); the number of elements stays the same. */
inline vfloat32m2_t blend_columns(const uint8_t *from, int bytes, vuint8m1_t left_at, vuint8m1_t right_at,
                                  vfloat32m2_t f, size_t vl)
{
    const vuint8m1_t  piece = __riscv_vle8_v_u8m1(from, (size_t)bytes);
    const vuint8mf2_t left  = __riscv_vlmul_trunc_v_u8m1_u8mf2(__riscv_vrgather_vv_u8m1(piece, left_at, vl));
    const vuint8mf2_t right = __riscv_vlmul_trunc_v_u8m1_u8mf2(__riscv_vrgather_vv_u8m1(piece, right_at, vl));

    /* right - left is exact in 16 bits, with its sign */
    const vint16m1_t   rise = __riscv_vreinterpret_v_u16m1_i16m1(__riscv_vwsubu_vv_u16m1(right, left, vl));
    const vfloat32m2_t base = __riscv_vfwcvt_f_xu_v_f32m2(__riscv_vzext_vf2_u16m1(left, vl), vl);
    return __riscv_vfmacc_vv_f32m2(base, f, __riscv_vfwcvt_f_x_v_f32m2(rise, vl), vl);
}
}  // namespace

template <ImageType Type>
void vec::k1_resize_rvv(const Image<uint8_t, Type>& in, ref::K1Roi roi, int out_w, int out_h, float *out)
{
    assert(roi.w > 0 && roi.h > 0);
    assert(out_w > 0 && out_w <= ref::K1_MAX_T && out_h > 0 && out_h <= ref::K1_MAX_T);
    constexpr int CHANNELS = (Type == ImageType::GRAY) ? 1 : 3;

    ref::K1Axis cols, rows;
    axis_rvv(roi.x, roi.w, in.Width(), out_w, cols);
    axis_rvv(roi.y, roi.h, in.Height(), out_h, rows);
    ColumnBlocks blocks;
    split_columns(cols, CHANNELS, out_w, blocks);

    for (int c = 0; c < CHANNELS; c++)
    {
        float *plane = out + c * out_w * out_h;
        for (int y = 0; y < out_h; y++)
        {
            const uint8_t *top_row = in.GetPtr(0, rows.i0[y]) + c;
            const uint8_t *bot_row = in.GetPtr(0, rows.i1[y]) + c;
            const float    fy      = rows.frac[y];

            for (int b = 0; b < blocks.count; b++)
            {
                const int    x  = blocks.first[b];
                const size_t vl = blocks.columns[b];         /* floats in e32m2 */
                const vuint8m1_t   left  = __riscv_vle8_v_u8m1(blocks.left + x, vl);
                const vuint8m1_t   right = __riscv_vle8_v_u8m1(blocks.right + x, vl);
                const vfloat32m2_t fx    = __riscv_vle32_v_f32m2(cols.frac + x, vl);

                const vfloat32m2_t top = blend_columns(top_row + blocks.start[b], blocks.bytes[b], left, right, fx, vl);
                const vfloat32m2_t bot = blend_columns(bot_row + blocks.start[b], blocks.bytes[b], left, right, fx, vl);
                const vfloat32m2_t v = __riscv_vfmacc_vf_f32m2(top, fy, __riscv_vfsub_vv_f32m2(bot, top, vl), vl);
                __riscv_vse32_v_f32m2(plane + y * out_w + x, v, vl);
            }
        }
    }
}

template void vec::k1_resize_rvv(const Image<uint8_t, ImageType::GRAY>&, ref::K1Roi, int, int, float *);
template void vec::k1_resize_rvv(const Image<uint8_t, ImageType::RGB>&, ref::K1Roi, int, int, float *);
