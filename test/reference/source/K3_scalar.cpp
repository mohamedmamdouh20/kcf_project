#include "K3_scalar.hpp"
#include "riscv_math.hpp"   // <cmath> is not available on bare metal

/* Bilinear voting: a pixel votes for its own cell (HOME) and for the closest neighbour (NEXT).
   The weight falls linearly with the distance to the cell centre: 1 - distance / 4. The pixel
   centres in a cell are 1.5, 0.5, 0.5 and 1.5 pixels from its centre. */
static const float HOME[ref::K3_CELL] = { 0.625f, 0.875f, 0.875f, 0.625f };
static const float NEXT[ref::K3_CELL] = { 0.375f, 0.125f, 0.125f, 0.375f };
static const int   STEP[ref::K3_CELL] = { -1, -1, 1, 1 };        /* which side the neighbour is on */

void ref::k3_histogram_scalar(const float *mag, const uint8_t *bin, int w, int h, float *hist, float *work)
{
    const int grid_w = w / K3_CELL, grid_h = h / K3_CELL;
    const int cells  = grid_w * grid_h;

    /* The scratch grid has one extra cell on every side. Votes for a cell outside the image land
       there and are dropped, so the inner loop needs no border checks. */
    const int pad_w = grid_w + 2;
    const int plane = pad_w * (grid_h + 2);
    for (int i = 0; i < plane * K3_SIGNED; i++) work[i] = 0.0f;

    /* Loop order: one pixel position (py, px) of the cell, then all the cells of a row. Two
       cells never write to the same place at the same position, so the RVV version can take
       several cells at once without write conflicts. */
    for (int gy = 0; gy < grid_h; gy++)
    {
        for (int py = 0; py < K3_CELL; py++)
        {
            const int row = (gy * K3_CELL + py) * w;
            for (int px = 0; px < K3_CELL; px++)
            {
                const float w_home = HOME[py] * HOME[px];
                const float w_side = HOME[py] * NEXT[px];
                const float w_vert = NEXT[py] * HOME[px];
                const float w_diag = NEXT[py] * NEXT[px];
                const int   dx = STEP[px];
                const int   dy = STEP[py] * pad_w;

                for (int gx = 0; gx < grid_w; gx++)
                {
                    const int   i    = row + gx * K3_CELL + px;
                    const float m    = mag[i];
                    float      *vote = work + bin[i] * plane + (gy + 1) * pad_w + (gx + 1);
                    vote[0]       = fmaf(m, w_home, vote[0]);
                    vote[dx]      = fmaf(m, w_side, vote[dx]);
                    vote[dy]      = fmaf(m, w_vert, vote[dy]);
                    vote[dy + dx] = fmaf(m, w_diag, vote[dy + dx]);
                }
            }
        }
    }

    /* Copy the signed bins without the extra ring. Opposite directions (bin and bin + 9) are the
       same unsigned direction, so the unsigned bins are sums of two signed ones: voting for them
       pixel by pixel would double the writes above. */
    for (int k = 0; k < K3_UNSIGNED; k++)
    {
        for (int gy = 0; gy < grid_h; gy++)
        {
            for (int gx = 0; gx < grid_w; gx++)
            {
                const int   from = (gy + 1) * pad_w + (gx + 1);
                const int   cell = gy * grid_w + gx;
                const float a = work[k * plane + from];
                const float b = work[(k + K3_UNSIGNED) * plane + from];
                hist[k * cells + cell]                      = a + b;
                hist[(K3_UNSIGNED + k) * cells + cell]      = a;
                hist[(2 * K3_UNSIGNED + k) * cells + cell]  = b;
            }
        }
    }
}
