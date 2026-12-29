# KCF object tracker with RISC-V vector instructions

SI-Vision RISC-V Academy, final project

## 1. Summary

The tracker is given a box around an object in the first frame of a video, and then finds that object
in every later frame. We rewrote the KCF tracker for a processor without an operating system, and
wrote its six main kernels twice: in ordinary (scalar) code and with RISC-V Vector (RVV)
instructions, which work on many numbers at once.

| Result | Value |
|---|---|
| Whole tracker on XiangShan gem5 | **1.35 times faster** (10.48 to 7.79 million cycles per frame) |
| The same without the FFT of the features, which stays scalar | **2.6 times faster** |
| Tracking the "David" video, 471 frames | box centre within 20 pixels of the marked one in **100 %** of the frames |

Speed was measured on gem5, a simulator that counts clock cycles. Correct results were checked on
QEMU, a faster emulator that does not measure speed.

## 2. The algorithm

KCF (Kernelized Correlation Filter) learns what the target looks like, and in each new frame
measures how well every possible shift of the picture matches it. The best match is the new position.

For every frame:

1. **Search.** Cut out the area around the old position and describe it by its edges (K1 to K4).
   Compare it with the learned model at all shifts at once (K5), and take the best one (K6).
   This is done for three sizes: the same, 5 % smaller and 5 % larger.
2. **Move the box** to the best position and size.
3. **Learn.** Describe the area at the new position, and mix 1.2 % of it into the model.

Comparing all shifts one by one would be slow. The Fourier transform (FFT) turns it into one
multiplication per frequency, which is what makes KCF fast. The FFT is not one of the six kernels
and stays scalar, as the project requires.

## 3. The six kernels

A vector register holds 128 bits here: 4 floats. RVV can join up to 8 registers, so that one
instruction handles 32 floats. The code asks the processor for its vector length, so it also works
with longer registers.

| Kernel | What it does | Method | How the RVV version works |
|---|---|---|---|
| **K1** Resize | cuts out the search window and scales it to a fixed size | bilinear interpolation | loads a piece of a row and picks the neighbour pixels inside the register, then blends 16 pixels at a time |
| **K2** Gradients | finds the strength and direction of the edge at every pixel | central differences; 18 directions, without computing an angle | 16 pixels at a time; every `if` becomes a mask that selects the right result |
| **K3** Histogram | adds up the edges per direction in cells of 4 x 4 pixels | bilinear voting (FHOG) | one vector holds the left and right vote of one pixel |
| **K4** Normalize | removes the effect of lighting and fades out the borders | block normalization, truncation, Hann window; 31 features per cell | 8 cells at a time; each block norm is computed once instead of 4 times |
| **K5** Correlation | compares the picture with the model, and updates the model | Gaussian kernel correlation with complex numbers | 16 or 32 numbers at a time; the sums stay in registers; includes our own vector `exp` |
| **K6** Peak | finds the best match, with a fraction of a cell | maximum search, then a parabola through the neighbours | one vector pass finds the maximum, a second one finds its place |

## 4. Speed-up

All numbers are from XiangShan gem5 (KMHV3 model, 128-bit vectors), with real frames of the David
video. Speed-up = scalar cycles / RVV cycles. Below 1 means that RVV is slower.

### Each kernel alone

| Kernel | Speed-up |
|---|---|
| K1 Resize | 0.79 |
| K2 Gradients | **4.08** |
| K3 Histogram | 0.48 |
| K4 Normalize | **1.67** |
| K5 Correlation (whole detection step, with 3 scalar FFTs inside) | **2.34** |
| K6 Peak | **2.41** |

The steps inside K5: norm 14.08, complex division 4.46, cross spectrum 4.30, Gaussian 2.67,
complex multiplication 1.96, model update 1.71.

**Why K1 and K3 are slower.** Vectors are fast when the data lies next to each other in memory and every
element gets the same work. K1 and K3 do not work like that, while the simulated processor is very good
at ordinary code: it finishes 5 to 6 scalar instructions per cycle in these two kernels.

- **K1** needs four neighbours for every output pixel, from irregular places in the frame. The RVV version
  has to collect them inside registers first, and a register covers only about 8 output pixels at a
  time. The calculation that follows is short and does not win back that time.
- **K3** adds every pixel to a place that depends on its direction. Only the left and right vote of
  one pixel are next to each other, so a vector holds 2 numbers instead of 16 or 32. In our measurement
  of single operations, one such vector vote takes 13 to 18 cycles, and four scalar votes about 2.

### Whole tracker, one frame

The tracker lets us choose the version of each kernel. For the best speed it uses RVV for K2, K4, K5
and K6, and scalar code for K1 and K3.

| Part | Scalar cycles | Fastest mix, cycles | Speed-up | Share of the new time |
|---|---|---|---|---|
| K1 Resize (scalar in both) | 159,457 | 159,484 | 1.00 | 2.0 % |
| K2 Gradients | 1,935,390 | 385,540 | 5.02 | 4.9 % |
| K3 Histogram (scalar in both) | 220,737 | 220,401 | 1.00 | 2.8 % |
| K4 Normalize | 339,790 | 203,773 | 1.67 | 2.6 % |
| FFT of the features (scalar in both) | 6,143,122 | 6,122,870 | 1.00 | **78.6 %** |
| K5 Detect | 1,276,328 | 548,448 | 2.33 | 7.0 % |
| K5 Train | 400,202 | 146,611 | 2.73 | 1.9 % |
| K6 Peak | 3,557 | 1,324 | 2.69 | 0.0 % |
| **Whole tracker** | **10,481,235** | **7,790,223** | **1.35** | 100 % |

The number of instructions fell from 30.4 to 23.9 million.

**The bottleneck is the FFT.** It takes 59 % of the scalar time, and we did not vectorize it. Even if
all other parts took no time at all, the tracker could only become about 1.7 times faster. Without
this FFT, the rest went from 4.34 to 1.67 million cycles, which is 2.6 times faster.

### What we learned about the processor

We measured single instructions on gem5 and designed the kernels around the results:

- Setting the vector length costs about 14 cycles, so our main loops set it once, not in every round.
- Loading 8 floats from scattered addresses takes 28 cycles; a normal load takes about 9.
- One conversion instruction (`vfwcvt.f.xu.v`) gave wrong numbers on our gem5 and right ones on QEMU.
  K1 does not use it.

## 5. How it differs from the original author's code

We started from [KCFcpp](https://github.com/joaofaro/KCFcpp) by Joao Faro, Christian Bailer and
Joao F. Henriques. The algorithm and its settings are the same: HOG features, three sizes,
padding 2.5, learning rate 0.012. The way it is computed is different.

**Structure**

| | Original KCFcpp | Ours |
|---|---|---|
| Libraries | needs OpenCV | none; our own resize, FFT and `exp` |
| Runs on | a computer with an operating system | also a processor without one; fixed memory, no `malloc` in the kernels |
| Vector code | none written by hand | scalar and RVV version of every kernel |
| Features | gray, HOG, or HOG with colour (Lab) | HOG only |

**Calculation**

| Part | Original KCFcpp | Ours |
|---|---|---|
| K1 | rounds the resized pixels to whole numbers | keeps the fractions |
| K3 | writes up to 8 votes per pixel (signed and unsigned directions) | writes 4, and adds the unsigned directions up at the end |
| K4 | stores 108 values per cell, then reduces them to 31 | computes the 31 directly |
| K5 model | kept as a picture and transformed again for every comparison | kept in FFT form, so it is never transformed again |
| K5 comparison | one inverse FFT for each of the 31 channels | adds the channels first, then one inverse FFT |
| FFTs per frame | 379 | 135 |

The FFT counts come from reading both programs, for one frame with three sizes. The last three rows
give the same result mathematically, with much less work.

**Small changes in behaviour**

- A tiny margin (0.001 pixel) stops the box of a standing target from drifting through rounding.
- The box stays between 0.2 and 5 times its first size.
- K6 also computes the fraction when the peak is at the edge of the map.
- If the smaller size wins, the larger one is not tried.
- Very long or flat boxes get a minimum search area.

## 6. Is it correct?

**Unit tests.** There are 740 tests: 478 for the scalar kernels, 202 for the RVV kernels and 60 for the
`Add` example. The scalar kernels are compared with their mathematical definition, and the RVV
kernels with the scalar ones, also for sizes that do not fill a whole vector. The last full run on
QEMU that we have on record passed all 739 tests of the version before; since then, the K5 norm was
changed and one test was added.

**On gem5**, every kernel benchmark also compares the RVV output with the scalar one. No value was
outside its limit.

**Real video.** The tracker followed the "David" video on QEMU, given only the first box:

| | Scalar | RVV (all six kernels) |
|---|---|---|
| Box centre within 20 pixels | 100 % | 100 % |
| Average centre error | 4.51 pixels | 4.57 pixels |
| Average overlap with the marked box (IoU) | 0.775 | 0.773 |
| Frames with an overlap above 0.5 | 97.4 % | 96.0 % |

Starting every frame from the same position, the RVV result of K1 to K5 is within 0.011 % of the
scalar one, and the boxes are the same in 470 of 471 frames. In the other frame (260) two places
match equally well to six digits, and rounding decides which one wins; the boxes differ by 0.07 pixel.

If the two trackers run on their own for the whole video, their boxes move up to 9.4 pixels apart. The
tracker starts its search at a whole pixel, so a tiny rounding difference (24.004 and 23.996) can
select another pixel, and every later frame builds on that. The scalar code does the same when its box is
moved by 0.001 pixel.

## 7. Limits

- The speed of the whole tracker was measured on one frame, because gem5 is very slow.
- One real video was tested.
- We have not yet compared our boxes with those of the original program on a real video.
- The FFT is scalar and takes most of the time. It is the first thing to improve.

## 8. Sources

- J. F. Henriques, R. Caseiro, P. Martins, J. Batista: "High-Speed Tracking with Kernelized
  Correlation Filters", IEEE TPAMI 37(3), 2015. [arXiv:1404.7584](https://arxiv.org/abs/1404.7584)
- Original program: [KCFcpp](https://github.com/joaofaro/KCFcpp)
- The build system, image class and test framework come from the academy's `RVV_Vision_Kernel` example.
- "David" video and marked boxes: [OpenCV test data](https://github.com/opencv/opencv_extra). The speed
  measurements use three frames of the same sequence, stored in `images/kcf_seq.hpp`.
