#!/usr/bin/env python3
"""Writes the fixed vision image set (eval/vision/images/*.ppm, binary P6 RGB).

Sources: two pictures from the llama.cpp repository (MIT) and two synthetic
patterns. Sizes are chosen to exercise padding to multiples of 40 px, the
2x2 merge, non-square grids, and position-embedding interpolation; all stay
far below the 4096-token cap, so no resampling happens in the reference.
PPM keeps both sides free of image decoders.

  bench/oracle/make_vision_images.py --llama ~/llama.cpp
"""
import argparse
import math
import pathlib

from PIL import Image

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama", required=True, type=pathlib.Path)
    a = ap.parse_args()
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
