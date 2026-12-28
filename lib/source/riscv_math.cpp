// Bare-metal definitions of the functions declared in riscv_math.hpp. The hosted (qemu) build
// gets them from libm, so this file is empty there.

#ifdef RISCV_BAREMETAL

#include "riscv_math.hpp"
#include <cstdint>

namespace
{
constexpr double PI      = 3.14159265358979323846;
constexpr double TWO_PI  = 2.0 * PI;
constexpr double HALF_PI = 0.5 * PI;

// Bring an angle into [-pi, pi]. The kernels only use angles of a few turns.
double WrapAngle(double x)
{
    const double turns = x / TWO_PI;
    const int64_t whole = (int64_t)(turns >= 0.0 ? turns + 0.5 : turns - 0.5);
    return x - (double)whole * TWO_PI;
}
}  // namespace

extern "C"
{
// One RISC-V instruction.
double sqrt(double x)                  { double r; asm("fsqrt.d %0, %1" : "=f"(r) : "f"(x)); return r; }

// Taylor series after folding the angle into [-pi/2, pi/2]; 10 more terms after the first
// bring the error below 1e-15 there.
double sin(double x)
{
    x = WrapAngle(x);
    if (x > HALF_PI)  x = PI - x;
    if (x < -HALF_PI) x = -PI - x;

    double term = x, sum = x;
    for (int k = 1; k <= 10; k++)
    {
        term *= -x * x / (double)((2 * k) * (2 * k + 1));
        sum += term;
    }
    return sum;
}

double cos(double x) { return sin(x + HALF_PI); }
}  // extern "C"

#endif
