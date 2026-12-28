/*
 * Diagnosis, not a result for the report. On gem5 the RVV K1 is wrong although it is right on
 * QEMU, and K1 and K3 are slower than scalar. This program shows
 *   part 1: which step of K1 gives another value, and whether the scalar or the RVV one is right;
 *   part 2: how many cycles the instructions used by K1 and K3 take.
 */
#include "kcf_benchmark.hpp"
#include "riscv_math.hpp"      // fmaf, floorf
#include <cstddef>
#include <riscv_vector.h>

static ref::KcfState state;
static float out_scalar[ref::KCF_MAX_SIDE * ref::KCF_MAX_SIDE], out_rvv[ref::KCF_MAX_SIDE * ref::KCF_MAX_SIDE];

// ---- part 1 -------------------------------------------------------------------------------

static int as_bits(float f)
{
    union { float f; int i; } u;
    u.f = f;
    return u.i;
}

// Prints how many values differ, and the first few with their exact bits.
static void Compare(const char *what, const float *a, const float *b, int n)
{
    int different = 0;
    for (int i = 0; i < n; i++)
    {
        if (as_bits(a[i]) == as_bits(b[i])) continue;
        if (different++ < 6)
            printf("  %s [%d]: scalar %f (%x), rvv %f (%x)\n", what, i, a[i], as_bits(a[i]), b[i], as_bits(b[i]));
    }
    printf("%s: %d of %d differ\n", what, different, n);
}

// The steps of axis_rvv in K1_rvv.cpp, each one stored.
struct AxisSteps { float mid[ref::K1_MAX_T], pos[ref::K1_MAX_T], base[ref::K1_MAX_T], frac[ref::K1_MAX_T]; };

static void StepsRvv(float step, int n, AxisSteps &s)
{
    for (int j = 0; j < n; )
    {
        const size_t vl = __riscv_vsetvl_e32m4(n - j);
        const vuint32m4_t  index = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), (uint32_t)j, vl);
        const vfloat32m4_t mid   = __riscv_vfadd_vf_f32m4(__riscv_vfcvt_f_xu_v_f32m4(index, vl), 0.5f, vl);
        const vfloat32m4_t pos   = __riscv_vfmacc_vf_f32m4(__riscv_vfmv_v_f_f32m4(-0.5f, vl), step, mid, vl);
        vint32m4_t left = __riscv_vfcvt_rtz_x_f_v_i32m4(pos, vl);
        const vbool8_t above = __riscv_vmfgt_vv_f32m4_b8(__riscv_vfcvt_f_x_v_f32m4(left, vl), pos, vl);
        left = __riscv_vmerge_vvm_i32m4(left, __riscv_vsub_vx_i32m4(left, 1, vl), above, vl);
        const vfloat32m4_t base = __riscv_vfcvt_f_x_v_f32m4(left, vl);
        __riscv_vse32_v_f32m4(s.mid + j, mid, vl);
        __riscv_vse32_v_f32m4(s.pos + j, pos, vl);
        __riscv_vse32_v_f32m4(s.base + j, base, vl);
        __riscv_vse32_v_f32m4(s.frac + j, __riscv_vfsub_vv_f32m4(pos, base, vl), vl);
        j += (int)vl;
    }
}

static void StepsScalar(float step, int n, AxisSteps &s)
{
    for (int j = 0; j < n; j++)
    {
        s.mid[j]  = (float)j + 0.5f;
        s.pos[j]  = fmaf(s.mid[j], step, -0.5f);
        s.base[j] = floorf(s.pos[j]);
        s.frac[j] = s.pos[j] - s.base[j];
    }
}

static void CheckAxis(const char *name, int roi_len, int out_len)
{
    static AxisSteps a, b;
    static float exact[ref::K1_MAX_T];
    const float step = (float)roi_len / (float)out_len;
    printf("-- %s: %d to %d pixels\n", name, roi_len, out_len);
    StepsScalar(step, out_len, a);
    StepsRvv(step, out_len, b);
    Compare("middle", a.mid, b.mid, out_len);
    Compare("position", a.pos, b.pos, out_len);
    Compare("floor", a.base, b.base, out_len);
    Compare("fraction", a.frac, b.frac, out_len);

    // The floor once more with integers only: this says which of the two is right.
    for (int j = 0; j < out_len; j++)
    {
        const int top = (2 * j + 1) * roi_len - out_len, bottom = 2 * out_len;
        exact[j] = (float)(top >= 0 ? top / bottom : -((bottom - 1 - top) / bottom));
    }
    Compare("scalar floor and integer floor (shown as rvv)", a.base, exact, out_len);
}

// The blending of K1, on made-up numbers.
static void CheckBlend()
{
    enum { N = 64 };
    static uint8_t left[N], right[N];
    static float f[N], a[N], b[N];
    for (int i = 0; i < N; i++)
    {
        left[i]  = (uint8_t)(i * 37 + 11);
        right[i] = (uint8_t)(i * 91 + 200);
        f[i]     = (float)(i * 13 % 64) / 64.0f;
        a[i]     = fmaf(f[i], (float)right[i] - (float)left[i], (float)left[i]);
    }
    for (int i = 0; i < N; )
    {
        const size_t vl = __riscv_vsetvl_e32m2(N - i);
        const vuint8mf2_t  l = __riscv_vle8_v_u8mf2(left + i, vl), r = __riscv_vle8_v_u8mf2(right + i, vl);
        const vint16m1_t   d = __riscv_vreinterpret_v_u16m1_i16m1(__riscv_vwsubu_vv_u16m1(r, l, vl));
        const vfloat32m2_t base = __riscv_vfwcvt_f_xu_v_f32m2(__riscv_vzext_vf2_u16m1(l, vl), vl);
        __riscv_vse32_v_f32m2(b + i, __riscv_vfmacc_vv_f32m2(base, __riscv_vle32_v_f32m2(f + i, vl),
                                                            __riscv_vfwcvt_f_x_v_f32m2(d, vl), vl), vl);
        i += (int)vl;
    }
    printf("-- blend\n");
    Compare("blend", a, b, N);
}

// Single instructions, against the same calculation in plain C++. All on 8 or 16 made-up values.
static void Report(const char *name, int wrong, int n) { printf("%s: %d of %d wrong\n", name, wrong, n); }

static void CheckInstructions()
{
    enum { N = 16 };
    static uint8_t  byte[N], other[N], place[N], byte_out[N];
    static uint16_t half[N], half_out[N];
    static uint32_t word_out[N];
    static float    float_out[N];
    for (int i = 0; i < N; i++)
    {
        byte[i]  = (uint8_t)(i * 37 + 11);
        other[i] = (uint8_t)(i * 91 + 200);
        place[i] = (uint8_t)(i * 7 % N);
        half[i]  = (uint16_t)(i * 1000 + 5);
    }
    printf("-- single instructions\n");
    int wrong = 0;
    __riscv_vse8_v_u8m1(byte_out, __riscv_vrgather_vv_u8m1(__riscv_vle8_v_u8m1(byte, N), __riscv_vle8_v_u8m1(place, N), N), N);
    for (int i = 0; i < N; i++) wrong += byte_out[i] != byte[place[i]];
    Report("vrgather", wrong, N);

    wrong = 0;
    __riscv_vse32_v_u32m4(word_out, __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(byte, N), N), N);
    for (int i = 0; i < N; i++) wrong += word_out[i] != byte[i];
    Report("vzext.vf4", wrong, N);

    wrong = 0;
    __riscv_vse16_v_u16m1(half_out, __riscv_vzext_vf2_u16m1(__riscv_vle8_v_u8mf2(byte, 8), 8), 8);
    for (int i = 0; i < 8; i++) wrong += half_out[i] != byte[i];
    Report("vzext.vf2", wrong, 8);

    wrong = 0;
    __riscv_vse16_v_u16m1(half_out, __riscv_vwsubu_vv_u16m1(__riscv_vle8_v_u8mf2(byte, 8), __riscv_vle8_v_u8mf2(other, 8), 8), 8);
    for (int i = 0; i < 8; i++) wrong += half_out[i] != (uint16_t)(byte[i] - other[i]);
    Report("vwsubu", wrong, 8);

    wrong = 0;
    __riscv_vse32_v_f32m2(float_out, __riscv_vfwcvt_f_xu_v_f32m2(__riscv_vle16_v_u16m1(half, 8), 8), 8);
    for (int i = 0; i < 8; i++)
    {
        if (float_out[i] == (float)half[i]) continue;
        if (wrong++ < 3) printf("  %d became %f (%x)\n", (int)half[i], float_out[i], as_bits(float_out[i]));
    }
    Report("vfwcvt.f.xu", wrong, 8);
}

// The steps of the K5 norm that were wrong on gem5: adding all lanes, and a tail-undisturbed round.
static void CheckNormSteps()
{
    enum { N = 256 };
    static float value[N], lanes[N];
    const int full = (int)__riscv_vsetvl_e32m8(N), half = full / 2;
    float expected = 0.0f;
    for (int i = 0; i < full; i++) { value[i] = (float)(i + 1); expected += value[i]; }

    const vfloat32m8_t v    = __riscv_vle32_v_f32m8(value, full);
    const vfloat32m1_t zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    printf("vfredusum m8: %f, expected %f\n",
           __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m8_f32m1(v, zero, full)), expected);
    printf("vfredosum m8: %f, expected %f\n",
           __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m8_f32m1(v, zero, full)), expected);

    // The first half becomes v + v * v, the second half must stay v.
    __riscv_vse32_v_f32m8(lanes, __riscv_vfmacc_vv_f32m8_tu(v, v, v, half), full);
    int wrong_first = 0, wrong_rest = 0;
    for (int i = 0; i < half; i++) wrong_first += lanes[i] != value[i] + value[i] * value[i];
    for (int i = half; i < full; i++) wrong_rest += lanes[i] != value[i];
    Report("vfmacc tail undisturbed, changed lanes", wrong_first, half);
    Report("vfmacc tail undisturbed, kept lanes", wrong_rest, full - half);
}

// ---- part 2 -------------------------------------------------------------------------------

alignas(64) static uint8_t memory[8192];
enum { ROUNDS = 400 };

// Times ROUNDS rounds of the instructions in body. a0 = memory, a1 = a second place 4096 bytes
// later, a2 = 7, a3 = 8, a4 = 32. The whole loop is one asm block, so the compiler adds nothing.
#define COST(name, setup, body)                                                                   \
    do {                                                                                          \
        for (int run = 0; run < 2; run++)            /* the first run only warms up */            \
        {                                                                                         \
            Timer timer;                                                                          \
            timer.Start();                                                                        \
            asm volatile("mv a0, %0\n li a1, 4096\n add a1, a0, a1\n li a2, 7\n li a3, 8\n"       \
                         "li a4, 32\n mv t0, %1\n" setup "\n1:\n" body                            \
                         "\n addi t0, t0, -1\n bnez t0, 1b\n"                                     \
                         : : "r"(memory), "r"((long)ROUNDS)                                       \
                         : "a0", "a1", "a2", "a3", "a4", "t0", "t1", "ft0", "ft1", "ft2", "ft3", "ft4", "memory");                   \
            timer.Stop();                                                                         \
            if (run == 1)                                                                         \
                printf("%s: %d cycles per 100 rounds\n", name, (int)(timer.ElapsedCycles() * 100 / ROUNDS)); \
        }                                                                                         \
    } while (0)

__attribute__((noinline)) static void Costs()
{
    printf("-- cost of instructions\n");
    COST("empty loop", "", "");
    COST("4 adds, one vector length", "vsetvli t1, a3, e32, m2, ta, ma",
         "vfadd.vv v8, v16, v16\n vfadd.vv v10, v16, v16\n vfadd.vv v12, v16, v16\n vfadd.vv v14, v16, v16");
    COST("4 adds, length set again to the same", "",
         "vsetvli t1, a3, e32, m2, ta, ma\n vfadd.vv v8, v16, v16\n vfadd.vv v10, v16, v16\n"
         "vsetvli t1, a3, e32, m2, ta, ma\n vfadd.vv v12, v16, v16\n vfadd.vv v14, v16, v16");
    COST("4 adds, length 7 then 8", "",
         "vsetvli t1, a2, e32, m2, ta, ma\n vfadd.vv v8, v16, v16\n vfadd.vv v10, v16, v16\n"
         "vsetvli t1, a3, e32, m2, ta, ma\n vfadd.vv v12, v16, v16\n vfadd.vv v14, v16, v16");
    COST("4 adds, same length, type e16 then e32", "vsetvli t1, a3, e32, m2, ta, ma",
         "vsetvli zero, zero, e16, m1, ta, ma\n vadd.vv v8, v16, v16\n vadd.vv v9, v16, v16\n"
         "vsetvli zero, zero, e32, m2, ta, ma\n vfadd.vv v12, v16, v16\n vfadd.vv v14, v16, v16");
    COST("4 adds, length 7 only", "vsetvli t1, a2, e32, m2, ta, ma",
         "vfadd.vv v8, v16, v16\n vfadd.vv v10, v16, v16\n vfadd.vv v12, v16, v16\n vfadd.vv v14, v16, v16");
    COST("4 adds, length set with vsetivli", "",
         "vsetivli zero, 8, e32, m2, ta, ma\n vfadd.vv v8, v16, v16\n vfadd.vv v10, v16, v16\n"
         "vsetivli zero, 8, e32, m2, ta, ma\n vfadd.vv v12, v16, v16\n vfadd.vv v14, v16, v16");
    COST("4 loads into the same register", "vsetivli zero, 4, e32, m1, ta, ma",
         "vle32.v v8, (a0)\n vle32.v v8, (a1)\n vle32.v v8, (a0)\n vle32.v v8, (a1)");
    COST("4 loads into different registers", "vsetivli zero, 4, e32, m1, ta, ma",
         "vle32.v v8, (a0)\n vle32.v v9, (a1)\n vle32.v v10, (a0)\n vle32.v v11, (a1)");
    COST("byte load, 16-byte address", "vsetivli zero, 16, e8, m1, ta, ma", "vle8.v v8, (a0)");
    COST("byte load, odd address", "vsetivli zero, 16, e8, m1, ta, ma\n addi a0, a0, 3", "vle8.v v8, (a0)");
    COST("byte load, 15 of 16", "vsetivli zero, 15, e8, m1, ta, ma", "vle8.v v8, (a0)");
    COST("vrgather", "vsetivli zero, 16, e8, m1, ta, ma\n vid.v v9", "vrgather.vv v10, v8, v9");
    COST("widening conversion to 8 floats", "vsetivli zero, 8, e16, m1, ta, ma\n vid.v v9", "vfwcvt.f.xu.v v10, v9");
    COST("indexed load, 8 floats", "vsetivli zero, 8, e32, m2, ta, ma\n vid.v v10\n vsll.vi v10, v10, 4",
         "vluxei32.v v8, (a0), v10");
    COST("strided load, 8 floats", "vsetivli zero, 8, e32, m2, ta, ma\n li a4, 16", "vlse32.v v8, (a0), a4");
    COST("vote: 2 floats, same place", "vsetivli zero, 2, e32, m1, ta, ma",
         "vle32.v v8, (a0)\n vfadd.vv v8, v8, v9\n vse32.v v8, (a0)");
    COST("vote: 4 floats, same place", "vsetivli zero, 4, e32, m1, ta, ma",
         "vle32.v v8, (a0)\n vfadd.vv v8, v8, v9\n vse32.v v8, (a0)");
    COST("vote: 2 floats, next place", "vsetivli zero, 2, e32, m1, ta, ma",
         "vle32.v v8, (a0)\n vfadd.vv v8, v8, v9\n vse32.v v8, (a0)\n addi a0, a0, 8");
    COST("vote: 4 floats, next place", "vsetivli zero, 4, e32, m1, ta, ma",
         "vle32.v v8, (a0)\n vfadd.vv v8, v8, v9\n vse32.v v8, (a0)\n addi a0, a0, 16");
    COST("vote: 4 scalar floats, next place", "fmv.w.x ft1, zero",
         "flw ft0, 0(a0)\n fadd.s ft0, ft0, ft1\n fsw ft0, 0(a0)\n flw ft2, 4(a0)\n fadd.s ft2, ft2, ft1\n"
         "fsw ft2, 4(a0)\n flw ft3, 8(a0)\n fadd.s ft3, ft3, ft1\n fsw ft3, 8(a0)\n flw ft4, 12(a0)\n"
         "fadd.s ft4, ft4, ft1\n fsw ft4, 12(a0)\n addi a0, a0, 16");
}

int main()
{
    EnableVectorUnit();
    PrepareTracker(state);
    Image<uint8_t> frame(kcf_seq_width, kcf_seq_height);
    LoadFrame(frame, 0);
    const int w = state.patch_w, h = state.patch_h;
    const ref::K1Roi roi = { 80, 13, 162, 211 };

    printf("K1 check: window %d x %d to patch %d x %d\n", roi.w, roi.h, w, h);
    CheckAxis("columns", roi.w, w);
    CheckAxis("rows", roi.h, h);
    CheckBlend();
    CheckInstructions();
    CheckNormSteps();
    ref::k1_resize_scalar(frame, roi, w, h, out_scalar);
    vec::k1_resize_rvv(frame, roi, w, h, out_rvv);
    printf("-- whole kernel\n");
    Compare("patch", out_scalar, out_rvv, w * h);

    Costs();
    printf("Output is correct.\n");      // no judgement: only tells that the program reached its end
    printf("end of check\n");            // shows whether gem5 loses the last line
    return 0;
}
