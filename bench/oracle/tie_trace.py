#!/usr/bin/env python3
"""Trace where two Qwen4 forward passes part, and whether a router tie did it.

Usage: tie_trace.py REF_DIR GOT_DIR [--jump 1e-3] [--tie 1e-4]

REF_DIR and GOT_DIR hold the stage dumps of the same prompt from two
backends (doli-validate --dump-layers TEXT --dump-dir DIR, e.g. --backend cpu
and --backend cuda). Prints each layer's residual ("l_out") relative error,
finds the first layer where it jumps above --jump, and lists that layer's
tokens whose top-8 expert sets differ, with the gap between the 8th and 9th
router logits in the reference. A divergence counts as a router tie when
every differing token's gap is below --tie (relative to the logits'
magnitude). Exit status: 0 no divergence, 1 divergence traced to ties,
2 divergence not explained by ties.
"""
import argparse
import os
import sys

import numpy as np


def load(d, stage, layer):
    return np.fromfile(os.path.join(d, f"{stage}-{layer}.f32"), np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("got")
    ap.add_argument("--jump", type=float, default=1e-3)
    ap.add_argument("--tie", type=float, default=1e-4)
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()

    layer, first = 0, None
    while os.path.exists(os.path.join(a.ref, f"l_out-{layer}.f32")):
        x, y = load(a.ref, "l_out", layer), load(a.got, "l_out", layer)
        rel = np.linalg.norm(x - y) / (np.linalg.norm(x) + 1e-30)
        print(f"layer {layer:3d}  l_out rel {rel:.2e}")
        if first is None and rel > a.jump:
            first = layer
        layer += 1
    if first is None:
        print("no divergence above", a.jump)
        return 0

    la = load(a.ref, "ffn_moe_logits", first).reshape(-1, a.experts)
    lb = load(a.got, "ffn_moe_logits", first).reshape(-1, a.experts)
    k = a.top
    ties, other = 0, 0
    for t in range(la.shape[0]):
        sa = np.argsort(-la[t], kind="stable")
        sb = np.argsort(-lb[t], kind="stable")
        if set(sa[:k]) == set(sb[:k]):
            continue
        gap = (la[t][sa[k - 1]] - la[t][sa[k]]) / max(abs(la[t][sa[k - 1]]), 1e-30)
        kind = "tie" if gap < a.tie else "NOT A TIE"
        ties += gap < a.tie
        other += gap >= a.tie
        print(f"layer {first} token {t}: experts {sa[k - 1]}/{sa[k]} gap {gap:.1e} (relative)  {kind}")
    if ties + other == 0:
        print(f"layer {first}: same expert sets on every token; the jump is not routing")
        return 2
    return 1 if other == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
