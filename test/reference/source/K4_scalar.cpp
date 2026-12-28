#include "K4_scalar.hpp"
#include <cfloat>
#include "riscv_math.hpp"   // <cmath> is not available on bare metal

void ref::k4_make_hann(int rows, int cols, float *hann)
{
    const double TWO_PI = 2.0 * 3.14159265358979323846;
    for (int y = 0; y < rows; y++)
    {
        const double wy = 0.5 * (1.0 - cos(TWO_PI * y / (rows - 1)));
        for (int x = 0; x < cols; x++)
        {
            const double wx = 0.5 * (1.0 - cos(TWO_PI * x / (cols - 1)));
            hann[y * cols + x] = (float)(wy * wx);
        }
    }
}

void ref::k4_normalize_hann_scalar(const float *hist, const float *hann, int grid_w, int grid_h,
                                   float alpha, float *out, float *work)
{
    const int cells     = grid_w * grid_h;
    const int out_w     = grid_w - 2, out_h = grid_h - 2;
    const int out_cells = out_w * out_h;

    /* Scale factors of the reduction: 1 / sqrt(4 blocks) and 1 / sqrt(18 signed bins). */
    const float BIN_SCALE     = 0.5f;
    const float TEXTURE_SCALE = 0.235702260f;

    /* Energy of a cell = sum of its squared unsigned bins. Every cell is part of many blocks, so
       compute it once. */
    float *energy = work;
    for (int i = 0; i < cells; i++) energy[i] = 0.0f;
    for (int b = 0; b < K3_UNSIGNED; b++)
        for (int i = 0; i < cells; i++)
            energy[i] = fmaf(hist[b * cells + i], hist[b * cells + i], energy[i]);

    /* The other three cells of a 2 x 2 block lie at +-1 row and +-1 column. This block order
       gives the order of the 4 texture features: below-right, above-right, below-left, above-left. */
    const int BLOCK_DY[K4_BLOCKS] = { grid_w, -grid_w, grid_w, -grid_w };
    const int BLOCK_DX[K4_BLOCKS] = { 1, 1, -1, -1 };

    for (int y = 0; y < out_h; y++)
    {
        for (int x = 0; x < out_w; x++)
        {
            const int   cell     = (y + 1) * grid_w + (x + 1);
            const int   out_cell = y * out_w + x;
            const float window   = hann[out_cell];

            /* One division per block, then only multiplications. The epsilon keeps an empty
               block from dividing by zero. */
            float inv_norm[K4_BLOCKS], texture[K4_BLOCKS];
            for (int k = 0; k < K4_BLOCKS; k++)
            {
                const int   dy  = BLOCK_DY[k], dx = BLOCK_DX[k];
                const float sum = energy[cell] + energy[cell + dx] + energy[cell + dy] + energy[cell + dy + dx];
                inv_norm[k] = 1.0f / (sqrtf(sum) + FLT_EPSILON);
                texture[k]  = 0.0f;
            }

            /* Normalize by each of the 4 blocks, truncate, and add the 4 results: this gives the
               31 features directly, without storing the 108 values in between. */
            for (int s = 0; s < K3_SIGNED; s++)
            {
                const float v = hist[(K3_UNSIGNED + s) * cells + cell];
                float sum = 0.0f;
                for (int k = 0; k < K4_BLOCKS; k++)
                {
                    const float t = fminf(v * inv_norm[k], alpha);
                    sum        += t;
                    texture[k] += t;
                }
                out[s * out_cells + out_cell] = sum * BIN_SCALE * window;
            }
            for (int u = 0; u < K3_UNSIGNED; u++)
            {
                const float v = hist[u * cells + cell];
                float sum = 0.0f;
                for (int k = 0; k < K4_BLOCKS; k++) sum += fminf(v * inv_norm[k], alpha);
                out[(K3_SIGNED + u) * out_cells + out_cell] = sum * BIN_SCALE * window;
            }
            for (int k = 0; k < K4_BLOCKS; k++)
                out[(K3_BINS + k) * out_cells + out_cell] = texture[k] * TEXTURE_SCALE * window;
        }
    }
}
