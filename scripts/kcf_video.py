#!/usr/bin/env python3
"""
Tracks a whole video with the KCF tracker on QEMU, scores it, and draws the result.

    python3 scripts/kcf_video.py SEQUENCE [--out out_video] [--frames N]

SEQUENCE is a folder in one of these layouts:
    images.txt, region.txt, groundtruth.txt     (KCFcpp / VOT; what working_example uses)
    img/0001.jpg ..., groundtruth_rect.txt      (as downloaded from the OTB benchmark)

The tracker gets only the box of frame 1. It runs with the scalar kernels, and with the RVV version
of all six kernels. Then every box is compared with the one marked by hand:
    centre error      distance between the centres of the two boxes, in pixels
    precision@20px    part of the frames with a centre error of at most 20 pixels
    IoU               area shared by both boxes / area covered by them together; 1 = the same box
    success           part of the frames with an IoU above 0.5
Frame 1 is not scored, because its box is given.

A third run checks RVV against scalar frame by frame: before every frame the RVV tracker is put
where the scalar one is. Then these must agree:
    response maps     the result of K1 to K5, before the tracker chooses anything
    peak              K6 scalar and K6 RVV on the same map
    boxes             in at least 99 % of the frames
The tracker makes all-or-nothing choices: which cell is the highest, which whole pixel to start
from. When two choices are nearly tied, a rounding difference decides, and the boxes differ without
any kernel being wrong; such frames are listed. For the same reason the two free runs may drift
apart, because every frame builds on the one before. Their difference is printed, but not judged.

Output, in --out:  results.txt, boxes_scalar.txt, boxes_rvv.txt, boxes_same_start.txt, and
video.mp4 (needs ffmpeg) or video.gif (without it). Red = marked by hand, green = the RVV tracker.

Needs Pillow (sudo apt install python3-pil). QEMU checks correctness; it does not measure speed.
"""
import argparse
import math
import os
import re
import shutil
import subprocess
import sys

from PIL import Image, ImageDraw

ZOOM = 2                    # video pixels per frame pixel
FPS = 30
GIF_STEP = 3                # the GIF shows every third frame, to keep it small
MAX_CENTRE_ERROR = 20.0
MIN_IOU = 0.5
MIN_PRECISION = 0.8         # below this the target counts as lost
# RVV against scalar, one frame at a time. Measured on David: maps up to 0.013 % apart; with a small
# deliberate error in K5 training, 5 % in a typical frame.
SAME_MAP = 0.001            # largest allowed difference of the response maps, relative to the peak
SAME_BOX = 0.01             # boxes closer than this are the same, in pixels
MAX_TIES = 0.01             # part of the frames in which a near tie may lead to another box
OTB_FIRST_FRAME = {"david": 300}   # OTB marks David only from this image on


def read_boxes(path):
    """x, y, w, h per line. A line with 8 or more numbers is a polygon: take the box around it."""
    boxes = []
    with open(path) as f:
        for line in f:
            v = [float(t) for t in re.split(r"[,\s]+", line.strip()) if t]
            if len(v) >= 8:
                xs, ys = v[0:8:2], v[1:8:2]
                v = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
            if len(v) >= 4:
                boxes.append(v[:4])
    return boxes


def load_sequence(folder):
    """Returns the image paths, the box of frame 1, and the marked boxes."""
    folder = os.path.abspath(folder)
    listed = os.path.join(folder, "images.txt")
    if os.path.exists(listed):
        with open(listed) as f:
            names = [line.strip() for line in f if line.strip()]
        images = []
        for name in names:
            base = os.path.basename(name)       # the list may come from another computer
            for path in (os.path.join(folder, name), os.path.join(folder, base), os.path.join(folder, "img", base)):
                if os.path.exists(path):
                    images.append(path)
                    break
            else:
                sys.exit(f"{listed}: image not found: {name}")
        truth_file = os.path.join(folder, "groundtruth.txt")
        truth = read_boxes(truth_file) if os.path.exists(truth_file) else []
        region = read_boxes(os.path.join(folder, "region.txt"))
        if not region:
            sys.exit("region.txt has no box")
        return images, region[0], truth

    truth_file = os.path.join(folder, "groundtruth_rect.txt")
    img = os.path.join(folder, "img")
    if os.path.exists(truth_file) and os.path.isdir(img):
        images = [os.path.join(img, n) for n in sorted(os.listdir(img)) if n.lower().endswith((".jpg", ".png"))]
        truth = read_boxes(truth_file)
        if not truth:
            sys.exit(f"{truth_file} has no boxes")
        if len(images) > len(truth):
            start = OTB_FIRST_FRAME.get(os.path.basename(folder).lower(), 1) - 1
            images = images[start:start + len(truth)]
        return images, truth[0], truth
    sys.exit(f"{folder}: found neither images.txt nor img/ with groundtruth_rect.txt")


def read_map_checks(path):
    """The two numbers after each box in the same_start run: map difference, and 1 = same K6 peak."""
    with open(path) as f:
        rows = [line.split(",") for line in f if line.strip()]
    return [float(r[4]) for r in rows], [int(r[5]) for r in rows]


def centre_error(a, b):
    return math.hypot(a[0] + a[2] / 2 - b[0] - b[2] / 2, a[1] + a[3] / 2 - b[1] - b[3] / 2)


def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)


def scores(boxes, truth):
    """Skips frame 1 and frames that are not marked (size 0)."""
    pairs = [(b, t) for b, t in list(zip(boxes, truth))[1:] if t[2] > 0 and t[3] > 0]
    if not pairs:
        return None
    n = len(pairs)
    errors = [centre_error(b, t) for b, t in pairs]
    overlaps = [iou(b, t) for b, t in pairs]
    return {"frames": n,
            "precision": sum(e <= MAX_CENTRE_ERROR for e in errors) / n,
            "error": sum(errors) / n,
            "iou": sum(overlaps) / n,
            "success": sum(o > MIN_IOU for o in overlaps) / n}


def draw(images, boxes, truth, out):
    def frame(i):
        im = Image.open(images[i]).convert("RGB")
        im = im.resize((im.width * ZOOM, im.height * ZOOM), Image.NEAREST)
        d = ImageDraw.Draw(im)
        text = f"frame {i + 1}"
        if i < len(truth) and truth[i][2] > 0:
            x, y, w, h = (v * ZOOM for v in truth[i])
            d.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=2)
            text += f"   IoU {iou(boxes[i], truth[i]):.2f}"
        x, y, w, h = (v * ZOOM for v in boxes[i])
        d.rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=2)
        d.rectangle([0, 0, 330, 16], fill=(0, 0, 0))
        d.text((4, 2), text + "   green: KCF (RVV)   red: marked", fill=(255, 255, 255))
        return im

    if shutil.which("ffmpeg"):
        path = os.path.join(out, "video.mp4")
        w, h = frame(0).size
        ff = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                               "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", path],
                              stdin=subprocess.PIPE)
        for i in range(len(boxes)):
            ff.stdin.write(frame(i).tobytes())
        ff.stdin.close()
        if ff.wait() != 0:
            sys.exit("ffmpeg failed")
        return path
    print("ffmpeg not found (sudo apt install ffmpeg): writing a GIF instead of an mp4")
    path = os.path.join(out, "video.gif")
    shown = [frame(i).quantize(64) for i in range(0, len(boxes), GIF_STEP)]
    shown[0].save(path, save_all=True, append_images=shown[1:], duration=1000 * GIF_STEP // FPS, loop=0)
    return path


def main():
    p = argparse.ArgumentParser(description="Track a video with KCF on QEMU, score it and draw it")
    p.add_argument("sequence")
    p.add_argument("--out", default="out_video")
    p.add_argument("--frames", type=int, default=0, help="stop after this many frames (default: all)")
    p.add_argument("--app", default="build/example/KCF_video_qemu")
    p.add_argument("--run-with", default="qemu-riscv64 -cpu max,vlen=128", help="what starts the app; may be empty")
    a = p.parse_args()
    if not os.path.exists(a.app):
        sys.exit(f"{a.app} not found. Build it first: cmake --build build --target KCF_video_qemu")

    images, first, truth = load_sequence(a.sequence)
    if a.frames > 0:
        images = images[:a.frames]
    if not images:
        sys.exit("no images")
    os.makedirs(a.out, exist_ok=True)

    raw = os.path.join(a.out, "frames.gray")
    size = None
    with open(raw, "wb") as f:
        for path in images:
            im = Image.open(path).convert("L")
            size = size or im.size
            if im.size != size:
                sys.exit(f"{path}: all frames must have the same size")
            f.write(im.tobytes())
    print(f"{len(images)} frames of {size[0]} x {size[1]}, first box {first}", flush=True)

    running, files = [], {}
    for name, kernels in (("scalar", "scalar"), ("rvv", "all"), ("same_start", "same_start")):
        files[name] = os.path.join(a.out, f"boxes_{name}.txt")
        command = a.run_with.split() + [os.path.abspath(a.app), raw, str(size[0]), str(size[1])]
        command += [str(v) for v in first] + [kernels, files[name]]
        running.append(subprocess.Popen(command))
    if any([r.wait() != 0 for r in running]):
        sys.exit("the tracker stopped with an error")
    os.remove(raw)

    boxes = {name: read_boxes(path) for name, path in files.items()}
    if any(len(b) != len(images) for b in boxes.values()):
        sys.exit("the tracker did not write one box per frame")

    def differences(name):
        return [max(abs(s - v) for s, v in zip(bs, bv)) for bs, bv in zip(boxes["scalar"], boxes[name])]

    map_difference, same_peak = read_map_checks(files["same_start"])
    one_frame = differences("same_start")
    ties = [i + 1 for i, d in enumerate(one_frame) if not d <= SAME_BOX]
    checks = [all(d <= SAME_MAP for d in map_difference), all(same_peak), len(ties) <= MAX_TIES * len(images)]

    lines = [f"{os.path.basename(os.path.abspath(a.sequence))}: {len(images)} frames"]
    good = all(checks)
    for name in ("scalar", "rvv"):
        s = scores(boxes[name], truth)
        if s is None:
            lines.append(f"{name}: no marked boxes, so no scores")
            good = False
            continue
        lines.append(f"{name:6}: precision@20px {100 * s['precision']:.1f} %, mean centre error {s['error']:.2f} px, "
                     f"mean IoU {s['iou']:.3f}, success {100 * s['success']:.1f} %  ({s['frames']} frames scored)")
        good = good and s["precision"] >= MIN_PRECISION
    verdict = ["ok" if c else "WRONG" for c in checks]
    lines.append("RVV against scalar, same start in every frame:")
    lines.append(f"  response maps (K1-K5): at most {100 * max(map_difference):.4f} % apart, "
                 f"limit {100 * SAME_MAP:.1f} %: {verdict[0]}")
    lines.append(f"  peak (K6): the same in {sum(same_peak)} of {len(images)} frames: {verdict[1]}")
    lines.append(f"  boxes: the same in {len(images) - len(ties)} of {len(images)} frames, "
                 f"largest difference {max(one_frame):.3f} px: {verdict[2]}")
    if ties:
        lines.append(f"  frames with another box: {', '.join(map(str, ties[:10]))}{' ...' if len(ties) > 10 else ''}")
    lines.append(f"RVV against scalar, each on its own for the whole video: {max(differences('rvv')):.3f} px (not judged)")
    lines.append("Tracking is correct." if good else "Tracking is NOT correct.")
    print("\n".join(lines))
    with open(os.path.join(a.out, "results.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("video:", draw(images, boxes["rvv"], truth, a.out))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
