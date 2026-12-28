#pragma once

// Helpers shared by the KCF kernel tests (K1 .. K6).

#include "gtest_lite.hpp"
#include "riscv_utils.hpp"
#include "riscv_math.hpp"

// Fill n floats with values in [low, high]. The seed makes every run use the same data.
inline void FillRandom(float* data, int n, float low, float high, unsigned int seed)
{
    constexpr int STEPS = 10000;
    RandomInt<int> random(0, STEPS, seed);
    for (int i = 0; i < n; i++)
        data[i] = low + (high - low) * ((float)random.get() / (float)STEPS);
}

// |expected - actual| <= tolerance. False for NaN.
inline bool IsNear(double expected, double actual, double tolerance)
{
    const double diff = expected - actual;
    return diff <= tolerance && diff >= -tolerance;
}

// Counts wrong values and prints the first few, like CheckCorrectness does for images.
class MismatchCounter
{
public:
    void Check(const char* what, int index, double expected, double actual, double tolerance)
    {
        if (IsNear(expected, actual, tolerance)) return;
        if (count_ < 5)   // values are printed in millionths: klib's printf has no %f
            printf("Mismatch in %s at %d: expected = %d, actual = %d (x 1e-6)\n", what, index,
                   (int)(expected * 1e6), (int)(actual * 1e6));
        ++count_;
    }
    int Count() const { return count_; }

private:
    int count_ = 0;
};
