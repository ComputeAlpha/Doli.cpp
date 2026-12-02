#!/usr/bin/env python3
"""Reference dequantization fixture from llama.cpp's gguf-py.

For a few tensors of each storage type in the model, dequantizes selected rows
with gguf-py and records the float64 sum, the sum of squares and sampled values.
engine/tests/test_quant_model.cpp checks the engine's dequantization against it.

Usage: python3 -I bench/oracle/dequant_fixture.py <model.gguf> <llama.cpp dir> <out.json>
"""
import json
import sys

import numpy as np

# (tensor, expert or None, rows)
SELECTION = [
    ("blk.0.ffn_down_exps.weight", 0, [0, 1, 1151, 2303]),     # NVFP4
    ("blk.7.ffn_gate_up_exps.weight", 93, [0, 1000, 2303]),     # NVFP4
    ("blk.20.ffn_gate_up_exps.weight", 5, [0, 1234, 2303]),     # Q5_K
    ("blk.20.ffn_down_exps.weight", 127, [0, 2303]),            # Q8_0
    ("blk.0.attn_q.weight", None, [0, 1, 3071]),                # Q8_0
    ("token_embd.weight", None, [0, 32269, 200010]),            # Q8_0
    ("blk.5.attn_sink_proj.weight", None, [0, 23]),             # BF16
    ("blk.0.ffn_gate_inp.weight", None, [0, 127]),              # F32
]
SAMPLES = 64


def main():
    model, llama_dir, out = sys.argv[1:4]
    sys.path.insert(0, f"{llama_dir}/gguf-py")
    from gguf import GGUFReader
    from gguf.quants import dequantize

    reader = GGUFReader(model)
    tensors = {t.name: t for t in reader.tensors}
    cases = []
    for name, expert, rows in SELECTION:
        t = tensors[name]
        ne = [int(x) for x in t.shape]  # ggml order
        full = dequantize(t.data, t.tensor_type)  # shape reversed: [ne2, ne1, ne0]
        mat = full[expert] if expert is not None else full
        for r in rows:
            row = np.asarray(mat[r], dtype=np.float32)
            idx = np.linspace(0, ne[0] - 1, SAMPLES).astype(int)
            cases.append({
                "tensor": name,
                "type": t.tensor_type.name,
                "expert": expert,
                "row": r,
                "n": ne[0],
                "sum": float(np.sum(row, dtype=np.float64)),
                "sum_sq": float(np.sum(row.astype(np.float64) ** 2)),
                "samples": [[int(i), float(row[i])] for i in idx],
            })
    with open(out, "w") as f:
        json.dump({"generator": "gguf-py dequantize", "cases": cases}, f, indent=1)
        f.write("\n")
    print(f"wrote {len(cases)} rows to {out}")


if __name__ == "__main__":
    main()
