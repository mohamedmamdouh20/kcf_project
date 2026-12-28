#include "K6_scalar.hpp"

/* Top of the parabola through three neighbouring values, relative to the middle one: the true
   maximum usually lies between two cells. 0 if the three values are equal. */
static float parabola_offset(float left, float center, float right)
{
    const float curvature = 2.0f * center - left - right;
    return (curvature == 0.0f) ? 0.0f : 0.5f * (right - left) / curvature;
}

ref::K6Peak ref::k6_peak_scalar(const float *response, int rows, int cols)
{
    int best = 0;
    for (int i = 1; i < rows * cols; i++)
        if (response[i] > response[best]) best = i;          /* strict: the first maximum stays */
    return k6_refine_peak(response, rows, cols, best);
}

ref::K6Peak ref::k6_refine_peak(const float *response, int rows, int cols, int best)
{
    const int   y = best / cols, x = best % cols;
    const float value = response[best];

    /* The map is periodic, so the neighbour of an edge cell is on the opposite edge. */
    const int left  = (x == 0) ? cols - 1 : x - 1;
    const int right = (x == cols - 1) ? 0 : x + 1;
    const int up    = (y == 0) ? rows - 1 : y - 1;
    const int down  = (y == rows - 1) ? 0 : y + 1;

    K6Peak peak;
    peak.value = value;
    peak.dx = (float)x + parabola_offset(response[y * cols + left], value, response[y * cols + right]);
    peak.dy = (float)y + parabola_offset(response[up * cols + x], value, response[down * cols + x]);

    /* An index past the middle is a negative shift: 31 of 32 means -1. */
    if (x > cols / 2) peak.dx -= (float)cols;
    if (y > rows / 2) peak.dy -= (float)rows;
    return peak;
}
