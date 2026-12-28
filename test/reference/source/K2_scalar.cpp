#include "K2_scalar.hpp"
#include "riscv_math.hpp"   // <cmath> is not available on bare metal

const float ref::K2_COS[K2_DIRECTIONS] = { 1.0f,         0.939692621f,  0.766044443f,
                                           0.5f,         0.173648178f, -0.173648178f,
                                          -0.5f,        -0.766044443f, -0.939692621f };
const float ref::K2_SIN[K2_DIRECTIONS] = { 0.0f,         0.342020143f,  0.642787610f,
                                           0.866025404f, 0.984807753f,  0.984807753f,
                                           0.866025404f, 0.642787610f,  0.342020143f };

int ref::k2_orientation_bin(float gx, float gy)
{
    /* The projection of (gx, gy) on a direction is largest for the closest direction. A negative
       projection means the gradient points the opposite way, which is bin k + 9. So 9 products
       cover all 18 bins, and no angle has to be computed. */
    float best = 0.0f;
    int   bin  = 0;
    for (int k = 0; k < K2_DIRECTIONS; k++)
    {
        const float projection = fmaf(K2_COS[k], gx, K2_SIN[k] * gy);
        if (projection > best)       { best = projection;  bin = k; }
        else if (-projection > best) { best = -projection; bin = k + K2_DIRECTIONS; }
    }
    return bin;
}

void ref::k2_gradient_scalar(const float *in, int w, int h, int channels, float *mag, uint8_t *bin)
{
    const int plane = w * h;
    for (int y = 0; y < h; y++)
    {
        for (int x = 0; x < w; x++)
        {
            const int i = y * w + x;
            if (x == 0 || y == 0 || x == w - 1 || y == h - 1)
            {
                mag[i] = 0.0f;
                bin[i] = 0;
                continue;
            }

            /* Compare squared magnitudes: the order is the same, and only the winner needs the
               expensive square root. */
            float best_sq = -1.0f, best_gx = 0.0f, best_gy = 0.0f;
            for (int c = 0; c < channels; c++)
            {
                const float *p  = in + c * plane + i;
                const float  gx = p[1] - p[-1];              /* right - left */
                const float  gy = p[w] - p[-w];              /* down  - up   */
                const float  sq = fmaf(gy, gy, gx * gx);
                if (sq > best_sq) { best_sq = sq; best_gx = gx; best_gy = gy; }
            }
            mag[i] = sqrtf(best_sq);
            bin[i] = (uint8_t)k2_orientation_bin(best_gx, best_gy);
        }
    }
}
