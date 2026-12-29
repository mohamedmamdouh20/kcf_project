# RISC-V_CV

A RISC-V image-processing library (`vec::` kernels) with a scalar reference
implementation (`ref::`), unit tests, and benchmarks. The whole project
cross-compiles to RISC-V and builds **two images per test/benchmark**:

- **gem5** — bare-metal `.bin` images linked against the
  [nexus-am](https://github.com/OpenXiangShan/nexus-am) abstract-machine
  runtime, run on the **XiangShan gem5 fork** (XS-GEM5) for cycle-accurate
  simulation.
- **qemu-user** — static Linux ELFs (`<name>_qemu`) run under
  `qemu-riscv64` user-mode for fast functional validation.

## Prerequisites

- CMake >= 3.22.
- A GNU RISC-V cross toolchain providing `riscv64-linux-gnu-g++` (GCC 13+
  recommended; the build is validated with GCC 15).
- A checkout of **nexus-am** (provides the `am`/`klib` bare-metal runtime).
- A built **XS-GEM5** (`build/RISCV/gem5.opt`) and its `configs/example/kmhv3.py`.
- **QEMU user-mode** — `qemu-riscv64` from Debian/Ubuntu `qemu-user` (see
  [`SETUP.md`](SETUP.md) for the apt line).

If you don't have nexus-am, XS-GEM5, or QEMU yet, [`SETUP.md`](SETUP.md) walks
through the whole thing from an empty machine: host packages, cloning nexus-am
and XS-GEM5, building DRAMsim3 and gem5, then this project.

## Build

```bash
cmake -S . -B build \
  -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64_xs_toolchain.cmake \
  -DNEXUS_AM_HOME=$HOME/nexus-am -DGEM5_HOME=$HOME/GEM5
cmake --build build -j8
```

This cross-compiles the library, the unit tests, and the benchmarks. Each
test/benchmark produces a gem5 bare-metal `.bin` (via objcopy) and a static
Linux ELF `<name>_qemu`. The nexus-am `am`/`klib` archives are built
automatically as part of the build, so they always match the configured
architecture and `-march`.

If `AM_HOME` / `XIANG_GEM5` are already set in your environment (as the
reference setup does), you can omit the `-D` flags entirely:

```bash
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64_xs_toolchain.cmake
cmake --build build -j8
```

## Run 

**gem5** (cycle-accurate):

```bash
cmake --build build --target run_<app_name>_gem5
```

**qemu-user** (fast functional):

```bash
cmake --build build --target run_<app_name>_qemu
```

gem5 pass/fail is detected from the test summary regex (gem5 does not
propagate the guest's exit code). qemu-user tests use the guest exit code
directly (no PASS/FAIL regex).

Single unit-test
```bash
cmake --build build --target run_Add_test_qemu   # fast functional
cmake --build build --target run_Add_test_gem5   # cycle-accurate
```

All unit-tests
```bash
cmake --build build --target run_unit_tests_qemu   # fast functional
cmake --build build --target run_unit_tests_gem5   # cycle-accurate
```

Benchmarck 
```bash
cmake --build build --target run_Add_benchmark_gem5   # cycle-accurate
cmake --build build --target run_Add_benchmark_qemu   # fast functional
```

Benchmarks report cycle and retired-instruction counts on gem5 (milliseconds are
meaningless on a cycle-level simulator). Each gem5 run writes a raw UART log to
`build/<dir>/<target>.log` and gem5 stats to `build/<dir>/<target>-m5out/`.
Each qemu run tees to `build/<dir>/<target>.log` (e.g. `unit_tests_qemu.log`).

## Configuration variables

All install locations and flags are CMake cache variables, so anyone can point
the build at their own toolchain / nexus-am / gem5 / QEMU without editing the
build files. Pass them with `-D<VAR>=value` at configure time.

| Variable | Default | Meaning |
| --- | --- | --- |
| `NEXUS_AM_HOME` | `$AM_HOME`, else `~/nexus-am` | nexus-am checkout |
| `GEM5_HOME` | `$XIANG_GEM5`, else `~/GEM5` | XS-GEM5 checkout |
| `GEM5_BINARY` | `${GEM5_HOME}/build/RISCV/gem5.opt` | gem5 binary |
| `GEM5_CONFIG` | `${GEM5_HOME}/configs/example/kmhv3.py` | gem5 config script |
| `GEM5_EXTRA_ARGS` | `--disable-difftest` | Extra gem5 config arguments |
| `QEMU_BINARY` | `qemu-riscv64` on PATH | qemu-riscv64 user-mode emulator |
| `QEMU_CPU` | `max` | QEMU `-cpu` (default `max` for RVV + bitmanip/crypto) |
| `QEMU_EXTRA_ARGS` | (empty) | Extra qemu-riscv64 arguments |
| `RISCV_TOOLCHAIN_PREFIX` | `riscv64-linux-gnu-` | GNU toolchain triple prefix |
| `AM_ARCH` | `riscv64-xs` | nexus-am target architecture |
| `RISCV_MABI` | `lp64d` | RISC-V `-mabi` |
| `RISCV_MARCH` | `rv64gcv_zba_zbb_zbc_zbs_zbkb_zbkc_zbkx_zknd_zkne_zknh_zkr_zksed_zksh_zkt` | RISC-V `-march` |


## KCF kernels

The six kernels of the KCF tracker, each in two versions with the same inputs and outputs:

- **scalar**, namespace `ref`: `test/reference/include/K*_scalar.hpp` and `source/K*_scalar.cpp`
- **RVV** (vector instructions), namespace `vec`: `lib/include/K*_rvv.hpp` and `source/K*_rvv.cpp`

The RVV functions have the names below with `_rvv` in place of `_scalar`.

| Kernel | Function | Method |
|---|---|---|
| K1 | `k1_resize_scalar` | separable bilinear interpolation, replicate border |
| K2 | `k2_gradient_scalar` | central differences, maximum-projection orientation quantization |
| K3 | `k3_histogram_scalar` | FHOG histogram, bilinear spatial voting |
| K4 | `k4_normalize_hann_scalar` | overlapping-block L2 normalization, 108 to 31 reduction, Hann window |
| K5 | `k5_train_scalar`, `k5_detect_scalar` | multi-channel Gaussian kernel correlation, complex arithmetic |
| K6 | `k6_peak_scalar` | argmax with parabolic sub-pixel interpolation |

| Kernel | What the RVV version does | Compared with scalar |
|---|---|---|
| K1 | one normal load per piece of a row, then `vrgather` picks the left and right neighbours inside the register; first all the byte work of a row, then all the float work | same bits |
| K2 | the if / else of the 9 directions becomes masks and merges | same bits |
| K3 | one vector = the left and right vote of one pixel, which are next to each other in memory; 4 pixels overlap in time; no indexed loads or stores | relative error up to 1e-5 (other order of additions) |
| K4 | each block norm is computed once instead of 4 times; 8 cells at a time | relative error up to 1e-6 |
| K5 | complex arithmetic and `exp` on 16 or 32 values at a time; channel sums stay in registers | same bits, except the norm (1e-6) |
| K6 | maximum by reduction, then the first place that holds it | same bits |

**Speed rules, from measurements on gem5** (`Check_benchmark`): one `vsetvl` costs about 14 cycles, so
the main loops set the vector length once and never change the element size (`rvv_loop.hpp`).
Indexed and strided loads are slow (28 cycles for 8 floats). `vfwcvt.f.xu.v` gives wrong numbers on our
gem5 (8 of 8 in `Check_benchmark`), so K1 does not use it. The K5 norm was wrong there with
`vfredusum` and a tail-undisturbed round, so it uses neither. On QEMU all of these are right.

The counts of values are for 128-bit vector registers. The code asks the processor for the length,
so other lengths work without changes.

`fft_scalar` is supporting code for K5, not one of the six. Feature maps are planar
(one full plane per channel); `gray` and `RGB` input both work.

**Whole tracker:** `KCF_flow.hpp` / `KCF_flow.cpp` call the kernels for every frame. Call
`ref::kcf_flow_init(state, frame, box)` on the first frame and `ref::kcf_flow(state, frame)` on
every later one; it returns the new box. `state` (about 700 KB) must be static. Steps and default
settings follow KCFcpp (HOG, 3 scales, template 96), with small differences: K1 does not
round pixels, a standing target cannot drift from rounding noise, the box stays within 0.2 to 5
times its first size, very long or flat boxes get a minimum patch side of 24 pixels, K6 also
refines peaks on the edge of the map, and the larger size is not tried when the smaller one wins.
`KcfParams::rvv` chooses the version of each kernel: `ref::KCF_SCALAR` (default),
`ref::KCF_RVV_ALL`, `ref::KCF_RVV_FASTEST` (scalar K1 and K3, which are faster on gem5), or a sum
such as `ref::KCF_RVV_K2 + ref::KCF_RVV_K5`. The FFT is always scalar.
`KCF_flow_test.cpp` tests it on frames it draws itself, where the true box is known.

Tests: `test/unit_test/source/K1_test.cpp` ... `K6_test.cpp` and `K5_fft_test.cpp`. The scalar
kernels are compared with their definition, computed separately in the test, and the RVV kernels
with the scalar ones, including sizes that do not fill a whole vector.

### Running the KCF tests on Linux or WSL

The commands are the same as for `Add`, only the test names are new. There are 740 tests:
478 for the scalar kernels, 202 for the RVV kernels and 60 for `Add`. All 739 tests of
the previous version passed on QEMU; after that the K5 norm changed and one tracker test was added.

**1. Put the project in a folder whose path has no spaces.** The run commands are not expected
to work from a path with spaces. From WSL, for example:

```bash
mkdir -p ~/kcf_add_example
cp -ru "/mnt/f/si_vision/final project repo/author repo/KCFcpp/add_example/RVV_Vision_Kernel-main/." ~/kcf_add_example/
cd ~/kcf_add_example
```

Change the first path if your copy is somewhere else. The Linux copy does not update by
itself: after changing the Windows files, repeat all three steps.

**2. Build:**

```bash
cmake -S . -B build \
  -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64_xs_toolchain.cmake \
  -DNEXUS_AM_HOME=$HOME/nexus-am -DGEM5_HOME=$HOME/GEM5
cmake --build build -j8
```

Change the two `$HOME` paths if nexus-am or GEM5 is elsewhere. nexus-am, a built GEM5 and
QEMU must all be installed, even to run only on QEMU.

**3. Run on QEMU** (checks that the results are correct):

```bash
cmake --build build --target run_unit_tests_qemu      # every test, Add included
cmake --build build --target run_K1_test_qemu         # one kernel: K1 to K6
cmake --build build --target run_K5_fft_test_qemu     # the FFT used by K5
cmake --build build --target run_KCF_flow_test_qemu   # the whole tracker
```

A good run ends with `PASSED`. The output is also saved in `build/<dir>/<target>.log`.

**4. Run on gem5** (much slower): use the same names ending in `_gem5`, for example

```bash
cmake --build build --target run_K6_test_gem5
```

These runs are still correctness tests; the benchmarks below measure the speed.

### Tracking a whole video on QEMU

`scripts/kcf_video.py` tracks every frame of a sequence with the scalar and with the RVV kernels,
compares each box with the one marked by hand, and draws a video (red = marked, green = tracker).
It needs `sudo apt install python3-pil ffmpeg`.

```bash
cmake --fresh -S . -B build -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64_xs_toolchain.cmake \
  -DGEM5_EXTRA_ARGS="--disable-difftest;--maxinsts=2000000000"
cmake --build build --target KCF_video_qemu
python3 scripts/kcf_video.py ~/kcf_test/seqs/david --out ~/kcf_david
```

The "David" sequence is in OpenCV's test data. The video has 770 frames; boxes are marked for the last
471, from frame 300. The script knows this if the folder is named `david`:

```bash
mkdir -p ~/kcf_test/seqs/david/img && cd ~/kcf_test/seqs/david
U=https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/tracking/david
curl -fL -o david.webm $U/data/david.webm
curl -fL -o groundtruth_rect.txt $U/gt.txt
ffmpeg -i david.webm -vsync 0 img/%04d.png
```

RVV is checked against scalar with the same start position in every frame: the response maps (K1 to K5)
may differ by at most 0.1 % of the peak, K6 must find the same peak in the same map, and the boxes must
agree in at least 99 % of the frames. The boxes cannot always agree, because the tracker makes
all-or-nothing choices. In frame 260 of David two cells of the map are equal to six digits, and the
rounding decides which one is the peak: the boxes differ by 0.07 pixel. Over a whole video the two
trackers may drift apart by some pixels for the same reason, without any kernel being wrong.

The sequence folder is either `images.txt` + `region.txt` + `groundtruth.txt`, or `img/` +
`groundtruth_rect.txt` as in the OTB benchmark. The frames are not part of this repository.
Results: `results.txt`, the boxes, and `video.mp4`. QEMU does not measure speed.

### Measuring the speed on gem5

Only gem5 numbers count; the counters on QEMU are not cycles. gem5 stops after 40 million
instructions by default, too few for the tracker, so raise the limit once:

```bash
cmake --fresh -S . -B build \
  -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64_xs_toolchain.cmake \
  -DGEM5_EXTRA_ARGS="--disable-difftest;--maxinsts=2000000000"
```

```bash
cmake --build build --target run_K5_benchmark_gem5    # one kernel, scalar and RVV: K1 to K6
cmake --build build --target run_KCF_benchmark_gem5   # the whole tracker, per kernel and total
```

The tracker run is long: on gem5 it times one frame, on QEMU two. An earlier version with two frames
filled 8 GB of memory on gem5, so give WSL more than that if you can.

Every benchmark ends with `Output is correct.` and uses real frames (`images/kcf_seq.hpp`: 3 frames
of the "David" sequence, taken from the `working_example` project). The log is
`build/benchmark/<target>.log`.

### Running the KCF tests on Windows

The scalar tests also run with Visual Studio, without any RISC-V tools. From the project
folder:

```bat
scripts\run_tests_windows.bat
```

## How it works

- **Cross-compile** — `cmake/riscv64_xs_toolchain.cmake` selects the GNU RISC-V
  compilers and shared flags (`-static -mcmodel=medany -fno-rtti
  -fno-exceptions ...`). Freestanding-only flags (`-ffreestanding`, `-fno-builtin`,
  etc.) are applied per-target via `RISCV_BAREMETAL_COMPILE_FLAGS` on bare-metal
  images and libraries only.
- **Two image kinds** — bare-metal images link nexus-am's `am`/`klib` and
  objcopy to `.bin` for gem5. qemu-user images are static Linux ELFs built
  without nexus-am; `riscv_port.hpp` routes I/O to glibc when `RISCV_BAREMETAL`
  is not defined.
- **Bare-metal runtime** — under `RISCV_BAREMETAL`, the library
  (`lib/include/riscv_port.hpp`, `lib/source/riscv_runtime.cpp`) provides
  `operator new`/`delete` over klib's `malloc`/`free`, a `__cxa_pure_virtual`
  trap, cycle counters (`csrr cycle`/`instret` in `lib/include/riscv_timer.hpp`),
  and a static-constructor runner. nexus-am's runtime predates C++: it never
  runs `.init_array` and only enables the FPU, so the runtime enables the vector
  unit (`MSTATUS_VS`) and runs static constructors explicitly. A self-contained
  linker script (`cmake/riscv_init_array.ld`, a copy of nexus-am's
  `loader64.ld`/`section.ld` plus a `KEEP()`ed `.init_array`) keeps those
  constructors from being garbage-collected.
- **Link** — `riscv_add_baremetal_image(<source.cpp>)` creates the executable
  and objcopies the ELF to a raw `.bin`. Callers link `${PROJECT_NAME}` and
  `reference`, then the `riscv_baremetal_runtime` INTERFACE library, which
  supplies `am-${AM_ARCH}.a` and `klib-${AM_ARCH}.a` inside `--start-group`
  (the two archives reference each other) plus bare-metal link options.
- **Unit tests** — real GoogleTest cannot link against klib's bare-metal
  runtime, so `test/framework/include/gtest_lite.hpp` provides a minimal
  self-registering subset (`TEST`, `TEST_P`, `ASSERT_EQ`, `Values`, `Combine`,
  `INSTANTIATE_TEST_SUITE_P`, `RUN_ALL_TESTS`) with gtest-style output that
  ctest can match on.
- **Run on gem5** — `riscv_add_gem5_run(<target>)` takes the bare-metal
  executable target (e.g. `unit_tests_gem5`) and creates a `run_<target>` custom
  target plus a ctest entry (unless `RISCV_GEM5_NO_CTEST` is set on the target).
  The `.bin` path comes from the `RISCV_GEM5_BIN` property set by
  `riscv_add_baremetal_image`. Pass/fail regexes come from target properties
  `RISCV_GEM5_PASS_REGEX` / `RISCV_GEM5_FAIL_REGEX`.
- **Run on qemu-user** — `riscv_add_qemu_run(<target>)` takes the Linux ELF
  target (e.g. `unit_tests_qemu`) and creates `run_<target>` plus a ctest entry
  that runs the ELF under `qemu-riscv64`; ctest uses the guest exit code.

## Image I/O

- **qemu-user** — `Image::Read("in.pgm")` and `Image::Write("out.pgm")` use hosted
  libc to read/write PGM (P2/P5) and PPM (P3/P6). Writes are always binary P5/P6.
- **gem5** — no file I/O on the bare-metal runtime. Images are compiled in as
  headers (`scripts/image_to_header.py`) and loaded with
  `Image::Read(width, height, data)`. `Write` is not supported on gem5.

See [IMAGEIO.md](IMAGEIO.md) for formats and examples.
