#!/usr/bin/env python3
"""Writes the fixed vision image set (eval/vision/images/*.ppm, binary P6 RGB).

Sources: two pictures from the llama.cpp repository (MIT) and two synthetic
patterns. Sizes are chosen to exercise padding to multiples of 40 px, the
2x2 merge, non-square grids, and position-embedding interpolation; all stay
far below the 4096-token cap, so no resampling happens in the reference.
PPM keeps both sides free of image decoders.

  bench/oracle/make_vision_images.py --llama ~/llama.cpp

Large synthetic screenshots (Qwen4 oracle, not checked in: the test builds
the same pixels with engine/tests/test_vision.cpp's screen()):

  bench/oracle/make_vision_images.py --screens DIR
"""
import argparse
import math
import pathlib


OUT = pathlib.Path(__file__).resolve().parents[2] / "eval" / "vision" / "images"


def rainbow(w, h):
    im = Image.new("RGB", (w, h))
    px = im.load()
    cx, cy = w / 2, h / 2
    md = math.hypot(cx, cy)
    for y in range(h):
        for x in range(w):
            hue = (math.atan2(y - cy, x - cx) / (2 * math.pi)) % 1.0
            sat = min(math.hypot(x - cx, y - cy) / md, 1.0)
            i6 = int(hue * 6)
            f = hue * 6 - i6
            p, q, t = 1 - sat, 1 - sat * f, 1 - sat * (1 - f)
            rgb = [(1, t, p), (q, 1, p), (p, 1, t), (p, q, 1), (t, p, 1), (1, p, q)][i6 % 6]
            px[x, y] = tuple(int(round(c * 255)) for c in rgb)
    return im


def checker(w, h, cell):
    im = Image.new("RGB", (w, h))
    px = im.load()
    for y in range(h):
        for x in range(w):
            v = 230 if ((x // cell) + (y // cell)) % 2 else 25
            px[x, y] = (v, (x * 255) // max(w - 1, 1), (y * 255) // max(h - 1, 1))
    return im


def _h32(*vals):
    v = 0
    for k, x in zip((73856093, 19349663, 83492791, 2654435761), vals):
        v ^= (x * k) & 0xFFFFFFFF
    v ^= v >> 13
    v = (v * 0x5BD1E995) & 0xFFFFFFFF
    return v ^ (v >> 15)


def screen_px(x, y, w, h):
    """Screenshot-like synthetic pixel, integer arithmetic only (mirrored in C++)."""
    if y < 36:  # title bar with a few buttons
        if x >= w - 120 and x < w - 20 and 10 <= y < 26 and (x // 20) % 2 == 0:
            return (220, 80, 70)
        return (32, 36, 44)
    if x < 260:  # sidebar with entries
        row, within = (y - 36) // 28, (y - 36) % 28
        if 9 <= within < 19 and 20 <= x < 80 + (row * 37) % 140 and (x // 6) % 5 != 4:
            return (200, 200, 210)
        return (45 + (row % 2) * 6, 49 + (row % 2) * 6, 58 + (row % 2) * 6)
    if w - 520 <= x < w - 40 and 80 <= y < 380:  # picture panel
        return ((x - (w - 520)) * 255 // 479, (y - 80) * 255 // 299, ((x + y) * 3) % 256)
    cx, cy = x - 260, y - 36
    line, within = cy // 22, cy % 22
    length = 200 + (line * 97) % max(1, (w - 900) // 2)
    if 5 <= within < 16 and 40 <= cx < 40 + length:
        g, gx = (cx - 40) // 9, (cx - 40) % 9
        if (g * 7 + line * 3) % 13 != 0 and gx < 7 and _h32(g, line, within, gx) & 3:
            return (24, 26, 30) if line % 7 else (30, 90, 200)
    return (250, 250, 252) if line % 2 else (244, 245, 248)


def write_screen(path, w, h):
    rows = bytearray()
    for y in range(h):
        for x in range(w):
            rows.extend(screen_px(x, y, w, h))
    with open(path, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, h))
        f.write(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama", type=pathlib.Path)
    ap.add_argument("--screens", type=pathlib.Path)
    a = ap.parse_args()
    if a.screens:
        a.screens.mkdir(parents=True, exist_ok=True)
        # 1920x1080 stays below the default cap (2040 tokens); 2880x1620 is resized down
        for w, h in ((1920, 1080), (2880, 1620)):
            write_screen(a.screens / f"screen_{w}x{h}.ppm", w, h)
        return
    global Image
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    imgs = {
        # 320x244 -> padded 320x280: 8x7 merged tokens
        "photo_small": Image.open(a.llama / "tools/mtmd/test-1.jpeg").convert("RGB").resize((320, 244), Image.BICUBIC),
        # 640x488 -> 640x520 (16x13): the full-size photo, 16 px of padding
        "photo": Image.open(a.llama / "tools/mtmd/test-1.jpeg").convert("RGB"),
        # tall screenshot with alpha flattened on white: 215x403 -> 240x440 (6x11)
        "tall": None,
        # synthetic: 200x120 exact (5x3), 600x360 checker (15x9)
        "rainbow": rainbow(200, 120),
        "checker": checker(600, 360, 37),
    }
    src = Image.open(a.llama / "tools/mtmd/tests/test-1-positive.png").convert("RGBA")
    bg = Image.new("RGBA", src.size, (255, 255, 255, 255))
    imgs["tall"] = Image.alpha_composite(bg, src).convert("RGB").resize((215, 403), Image.BICUBIC)
    for name, im in imgs.items():
        im.save(OUT / f"{name}.ppm")
        print(name, im.size)


if __name__ == "__main__":
    main()
