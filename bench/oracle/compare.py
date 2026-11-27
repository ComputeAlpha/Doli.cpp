#!/usr/bin/env python3
"""Compare two capture directories written by capture.py (or by Doli's
validate tool, which writes the same format).

Reports per case: prompt token agreement, the first diverging output token,
and the largest absolute logprob difference over the top-k entries the two
runs share while their outputs agree.

  bench/oracle/compare.py <reference_dir> <candidate_dir> [--tol 0.05]

Exit status 0 when every case has identical prompt tokens, identical greedy
outputs and logprob differences within --tol.
"""

import argparse
import json
import pathlib
import sys


def load(d):
    return {p.stem: json.loads(p.read_text()) for p in sorted((pathlib.Path(d) / "generations").glob("*.json"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--tol", type=float, default=0.05, help="max |logprob difference| (nats)")
    args = ap.parse_args()

    ref, cand = load(args.reference), load(args.candidate)
    ok = True
    for cid in sorted(ref):
        if cid not in cand:
            print(f"{cid:<22} MISSING in candidate")
            ok = False
            continue
        r, c = ref[cid], cand[cid]
        prompt_same = r["prompt_tokens"] == c["prompt_tokens"]
        n = min(len(r["output_tokens"]), len(c["output_tokens"]))
        first_diff = next((i for i in range(n) if r["output_tokens"][i] != c["output_tokens"][i]), None)
        if first_diff is None and len(r["output_tokens"]) != len(c["output_tokens"]):
            first_diff = n
        agree = first_diff if first_diff is not None else n
        max_d = 0.0
        for rs, cs in zip(r["steps"][:agree], c["steps"][:agree]):
            ct = dict((i, lp) for i, lp in cs["top"])
            for i, lp in rs["top"]:
                if i in ct:
                    max_d = max(max_d, abs(lp - ct[i]))
        case_ok = prompt_same and first_diff is None and max_d <= args.tol
        ok &= case_ok
        status = "ok" if case_ok else "DIFF"
        diverge = "identical" if first_diff is None else f"diverge at token {first_diff}/{len(r['output_tokens'])}"
        print(f"{cid:<22} {status:<4} prompt {'same' if prompt_same else 'DIFFERENT'}  {diverge:<28} "
              f"max |dlogprob| {max_d:.4f}")
    extra = sorted(set(cand) - set(ref))
    if extra:
        print("only in candidate:", ", ".join(extra))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
