#!/usr/bin/env python3
"""Layer-by-layer check of the Qwen4 graph against llama.cpp (spec qwen4 14, Q1).

Compares the update each layer adds to the hyper-connection residual, with
every Doli layer reading llama.cpp's residual from the layer below
(doli-validate --dump-inject) and rounding activations as llama.cpp's CPU
backend does (DOLI_QWEN4_GGML_ROUNDING). That isolates each layer from the
model's amplification of rounding differences; a semantic difference shows
as a layer whose median error stands out.

  layer_check.py LLAMA_DIR DOLI_DIR [--limit 0.02] [--width 8192]

LLAMA_DIR: tensor_dump --out, pure CPU (l_last-N.f32).
DOLI_DIR:  doli-validate --dump-layers TEXT --dump-inject LLAMA_DIR --dump-dir.
bench/oracle/layer_check.sh runs both. Exit 1 when a layer's median relative
error exceeds the limit ([decision 2026-12-17]: 2%).
"""
import argparse
import pathlib
import sys

import numpy as np


def load(path):
    return np.fromfile(path, dtype=np.float32).astype(np.float64)


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_dir", type=pathlib.Path)
    ap.add_argument("doli_dir", type=pathlib.Path)
    ap.add_argument("--limit", type=float, default=0.02)
    ap.add_argument("--width", type=int, default=8192, help="hc * n_embd")
    a = ap.parse_args()

    layers = sorted(int(p.stem.split("-")[1]) for p in a.doli_dir.glob("l_out-*.f32"))
    if not layers:
        sys.exit(f"no l_out-N.f32 in {a.doli_dir}")
    worst = (0.0, -1)
    print("layer  median    p90       max (token)")
    for il in layers:
        d = load(a.doli_dir / f"l_out-{il}.f32").reshape(-1, a.width)
        ll = load(a.llama_dir / f"l_last-{il}.f32").reshape(-1, a.width)
        if il == 0:
            base = np.zeros_like(d)
        else:
            base = load(a.llama_dir / f"l_last-{il - 1}.f32").reshape(-1, a.width)
        # llama.cpp keeps only the last token at its final layer.
        d, base = d[-len(ll):], base[-len(ll):]
        r = np.array([rel(ll[t] - base[t], d[t] - base[t]) for t in range(len(ll))])
        med = float(np.median(r))
        worst = max(worst, (med, il))
        flag = "  <-- over the limit" if med > a.limit else ""
        print(f"{il:5d}  {med:.5f}  {np.quantile(r, 0.9):.5f}  {r.max():.4f} ({int(np.argmax(r))}){flag}")
    print(f"worst median {worst[0]:.5f} at layer {worst[1]}, limit {a.limit}")
    sys.exit(1 if worst[0] > a.limit else 0)


if __name__ == "__main__":
    main()
