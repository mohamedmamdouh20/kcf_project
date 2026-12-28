#pragma once

// Helpers shared by the KCF kernel tests (K1 .. K6).

#include <cstdint>

#include "gtest_lite.hpp"
#include "riscv_utils.hpp"
#include "riscv_math.hpp"

// Random numbers from 0 to 32767. Not rand(): every C library has its own rand(), so Windows,
// Linux (QEMU) and gem5 would each test different data. This gives the same numbers everywhere.
class PortableRandom
{
public:
    explicit PortableRandom(uint32_t seed) : state_(seed) {}
    int Get()
    {
        state_ = state_ * 214013u + 2531011u;        // linear congruential generator, modulo 2^32
        return (int)((state_ >> 16) & 0x7FFF);       // the upper bits are the more random ones
    }

private:
    uint32_t state_;
};

// Fill n floats with values in [low, high]. The same seed gives the same data on every system.
inline void FillRandom(float* data, int n, float low, float high, unsigned int seed)
{
    constexpr int STEPS = 10000;
    PortableRandom random(seed);
    for (int i = 0; i < n; i++)
        data[i] = low + (high - low) * ((float)(random.Get() % (STEPS + 1)) / (float)STEPS);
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
