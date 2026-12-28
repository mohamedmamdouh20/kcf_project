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

/* Where to read the two neighbours of every output column with ONE load: they are next to each
   other in the frame, except at a border, where both are the same pixel. There, read a real pair
   anyway and choose the weight that picks the right one: 0 = the first, 1 = the second. */
struct ColumnPairs
{
    uint16_t offset[ref::K1_MAX_T];              /* bytes from the start of the frame row */
    float    frac[ref::K1_MAX_T];
};

void column_pairs(const ref::K1Axis &axis, int frame_w, int channels, int out_w, ColumnPairs &pairs)
{
    for (int j = 0; j < out_w; )
    {
        const size_t vl = __riscv_vsetvl_e32m4(out_w - j);
        const vint32m4_t i0 = __riscv_vle32_v_i32m4(axis.i0 + j, vl);
        const vint32m4_t i1 = __riscv_vle32_v_i32m4(axis.i1 + j, vl);
        vfloat32m4_t frac = __riscv_vle32_v_f32m4(axis.frac + j, vl);

        const vbool8_t same = __riscv_vmseq_vv_i32m4_b8(i0, i1, vl);
        const vbool8_t last = __riscv_vmsgt_vx_i32m4_b8(i0, frame_w - 2, vl);   /* last column of the frame */
        frac = __riscv_vfmerge_vfm_f32m4(frac, 0.0f, same, vl);
        frac = __riscv_vfmerge_vfm_f32m4(frac, 1.0f, last, vl);
        const vint32m4_t first = __riscv_vmul_vx_i32m4(__riscv_vmin_vx_i32m4(i0, frame_w - 2, vl), channels, vl);

        __riscv_vse16_v_u16m2(pairs.offset + j,
                              __riscv_vncvt_x_x_w_u16m2(__riscv_vreinterpret_v_i32m4_u32m4(first), vl), vl);
        __riscv_vse32_v_f32m4(pairs.frac + j, frac, vl);
        j += (int)vl;
    }
}

/* a + f * (b - a) for the left and right neighbours of vl columns, all in one frame row.
   vluxei16 is an indexed load ("gather"): every element has its own address, row + offset.
     GRAY  the pair is 2 bytes: load 16 bits, the low byte is left, the high byte is right.
     RGB   one channel of the pair is 3 bytes apart: load 32 bits, the lowest byte is left and
           the highest is right; the two other channels in between are ignored. */
template <int CHANNELS>
inline vfloat32m4_t blend_columns(const uint8_t *row, vuint16m2_t offset, vfloat32m4_t frac, size_t vl)
{
    vfloat32m4_t left, right;
    if constexpr (CHANNELS == 1)
    {
        const vuint16m2_t pair = __riscv_vluxei16_v_u16m2((const uint16_t *)row, offset, vl);
        left  = __riscv_vfwcvt_f_xu_v_f32m4(__riscv_vand_vx_u16m2(pair, 0xFF, vl), vl);
        right = __riscv_vfwcvt_f_xu_v_f32m4(__riscv_vsrl_vx_u16m2(pair, 8, vl), vl);
    }
    else
    {
        const vuint32m4_t pair = __riscv_vluxei16_v_u32m4((const uint32_t *)row, offset, vl);
        left  = __riscv_vfcvt_f_xu_v_f32m4(__riscv_vand_vx_u32m4(pair, 0xFF, vl), vl);
        right = __riscv_vfcvt_f_xu_v_f32m4(__riscv_vsrl_vx_u32m4(pair, 24, vl), vl);
    }
    return __riscv_vfmacc_vv_f32m4(left, frac, __riscv_vfsub_vv_f32m4(right, left, vl), vl);
}
}  // namespace

template <ImageType Type>
void vec::k1_resize_rvv(const Image<uint8_t, Type>& in, ref::K1Roi roi, int out_w, int out_h, float *out)
{
    assert(roi.w > 0 && roi.h > 0);
    assert(out_w > 0 && out_w <= ref::K1_MAX_T && out_h > 0 && out_h <= ref::K1_MAX_T);
    constexpr int CHANNELS = (Type == ImageType::GRAY) ? 1 : 3;
    assert(in.Width() * CHANNELS <= 65536);

    if (in.Width() < 2)                          /* no pair of columns to load */
    {
        ref::k1_resize_scalar(in, roi, out_w, out_h, out);
        return;
    }

    ref::K1Axis cols, rows;
    axis_rvv(roi.x, roi.w, in.Width(), out_w, cols);
    axis_rvv(roi.y, roi.h, in.Height(), out_h, rows);
    ColumnPairs pairs;
    column_pairs(cols, in.Width(), CHANNELS, out_w, pairs);

    for (int c = 0; c < CHANNELS; c++)
    {
        float *plane = out + c * out_w * out_h;
        for (int y = 0; y < out_h; y++)
        {
            const uint8_t *top_row = in.GetPtr(0, rows.i0[y]) + c;
            const uint8_t *bot_row = in.GetPtr(0, rows.i1[y]) + c;
            const float    fy      = rows.frac[y];

            /* e32m4 for the floats goes with e16m2 for the offsets: the same number of elements */
            for (int x = 0; x < out_w; )
            {
                const size_t vl = __riscv_vsetvl_e32m4(out_w - x);
                const vuint16m2_t  offset = __riscv_vle16_v_u16m2(pairs.offset + x, vl);
                const vfloat32m4_t fx     = __riscv_vle32_v_f32m4(pairs.frac + x, vl);
                const vfloat32m4_t top = blend_columns<CHANNELS>(top_row, offset, fx, vl);
                const vfloat32m4_t bot = blend_columns<CHANNELS>(bot_row, offset, fx, vl);
                const vfloat32m4_t v = __riscv_vfmacc_vf_f32m4(top, fy, __riscv_vfsub_vv_f32m4(bot, top, vl), vl);
                __riscv_vse32_v_f32m4(plane + y * out_w + x, v, vl);
                x += (int)vl;
            }
        }
    }
}

template void vec::k1_resize_rvv(const Image<uint8_t, ImageType::GRAY>&, ref::K1Roi, int, int, float *);
template void vec::k1_resize_rvv(const Image<uint8_t, ImageType::RGB>&, ref::K1Roi, int, int, float *);
