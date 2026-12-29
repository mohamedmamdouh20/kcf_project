# KCF object tracker with RISC-V vector instructions

This project follows an object through a video. You give it a box around the object in the first frame,
and it finds the object in every later frame.

It is a C++ version of the KCF tracker (Kernelized Correlation Filter) for RISC-V processors. Its six
main kernels exist twice: in ordinary scalar code, and with RISC-V Vector (RVV) instructions, which
work on many numbers at once.

| Kernel | What it does | RVV speed-up on gem5 |
|---|---|---|
| K1 Resize | cuts out the search window and scales it | 0.79 |
| K2 Gradients | finds the edges | 4.08 |
| K3 Histogram | adds up the edges per cell | 0.48 |
| K4 Normalize | removes the effect of lighting | 1.67 |
| K5 Correlation | compares the picture with the learned model | 2.34 |
| K6 Peak | finds the best match | 2.41 |

**The whole tracker is 1.35 times faster.** It uses the faster version of each kernel, so K1 and K3
stay scalar. [REPORT.md](REPORT.md) explains the kernels, the results, and how this differs from the
original [KCFcpp](https://github.com/joaofaro/KCFcpp).

## Where things are

| Folder | Contents |
|---|---|
| `lib/` | the RVV kernels (`K1_rvv.cpp` to `K6_rvv.cpp`) |
| `test/reference/` | the scalar kernels, the FFT, and the whole tracker (`KCF_flow.cpp`) |
| `test/unit_test/` | the tests |
| `benchmark/` | the speed measurements |
| `example/`, `scripts/` | tracking a whole video |

## Setup

You need Linux, or WSL on Windows. The project runs on two programs:

- **QEMU** is fast and checks that the results are correct. It does not measure speed.
- **gem5** (the XiangShan version) is slow and measures the speed in clock cycles.

**1. Install the tools.** Follow steps 1 to 5 of [SETUP.md](SETUP.md): the compiler, QEMU, gem5 and
nexus-am (a small runtime for programs without an operating system). You can skip its `RISCV-CV`
download. All of them are needed, even to use only QEMU. For the video, also run:

```bash
sudo apt install python3-pil ffmpeg curl
```

**2. Get this project.** Use a folder without spaces in its path:

```bash
git clone https://github.com/mohamedmamdouh20/kcf_project.git
cd kcf_project
```

**3. Build it.** Change the two paths to where you put nexus-am and gem5:

```bash
cmake -S . -B build \
  -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64_xs_toolchain.cmake \
  -DNEXUS_AM_HOME=$HOME/workspace/nexus-am \
  -DGEM5_HOME=$HOME/workspace/GEM5 \
  -DGEM5_EXTRA_ARGS="--disable-difftest;--maxinsts=2000000000"
cmake --build build -j4
```

The last option lets gem5 run long enough for the whole tracker. All other settings are at the top of
`CMakeLists.txt`.

## Run

### Tests (QEMU)

```bash
cmake --build build --target run_unit_tests_qemu      # all tests
cmake --build build --target run_K1_test_qemu         # one kernel: K1 to K6
cmake --build build --target run_KCF_flow_test_qemu   # the whole tracker
```

A good run ends with `PASSED`.

### Speed (gem5)

```bash
cmake --build build --target run_K2_benchmark_gem5    # one kernel: K1 to K6
cmake --build build --target run_KCF_benchmark_gem5   # the whole tracker
```

A good run ends with `Output is correct.` The results are saved in `build/benchmark/`. The
whole tracker takes long and needs a lot of memory: give WSL more than 8 GB.

### Track a video (QEMU)

Download the "David" video once, and split it into pictures. Keep the folder name `david`: the script
uses it to start at frame 300, where the marked boxes begin.

```bash
mkdir -p ~/seqs/david/img
cd ~/seqs/david
U=https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/tracking/david
curl -fL -o david.webm $U/data/david.webm
curl -fL -o groundtruth_rect.txt $U/gt.txt
ffmpeg -i david.webm -vsync 0 img/%04d.png
```

Then, from the project folder:

```bash
cmake --build build --target KCF_video_qemu
python3 scripts/kcf_video.py ~/seqs/david --out ~/david_result
```

A good run ends with `Tracking is correct.` and writes `~/david_result/video.mp4`: green is the
tracker, red is the box marked by hand.

### On Windows, without RISC-V tools

This tests only the scalar code, with Visual Studio:

```bat
scripts\run_tests_windows.bat
```

## Authors

- [mohamedmamdouh20](https://github.com/mohamedmamdouh20)
- [mohamedossama1236-rgb](https://github.com/mohamedossama1236-rgb)

## Credits

- Algorithm: J. F. Henriques and others, "High-Speed Tracking with Kernelized Correlation Filters", 2015.
- Original program: [KCFcpp](https://github.com/joaofaro/KCFcpp).
- Build system and test framework: the `RVV_Vision_Kernel` example of the SI-Vision RISC-V Academy.
