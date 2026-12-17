#!/usr/bin/env python3
"""Render a prompt set with a running llama.cpp server's chat template.

Writes one JSON line per case: {"id", "prompt", "n_predict"}, the input of
bench/oracle/expert_usage.cpp. Rendering is capture.py's (same long-input
expansion and template kwargs).

  bench/oracle/render_prompts.py --prompts eval/engine_prompts/qwen4 --out rendered.jsonl

Standard library only.
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import capture  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8099")
    ap.add_argument("--prompts", required=True, help="directory holding prompts.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wait", type=int, default=600)
    args = ap.parse_args()

    capture.wait_ready(args.server, args.wait)
    cases = capture.load_jsonl(pathlib.Path(args.prompts) / "prompts.jsonl")
    with open(args.out, "w", encoding="utf-8") as f:
        for case in cases:
            text = capture.prompt_text(args.server, case)
            f.write(json.dumps({"id": case["id"], "prompt": text,
                                "n_predict": case["n_predict"]}, ensure_ascii=False) + "\n")
            print(f"{case['id']}: {len(text)} chars", file=sys.stderr)


if __name__ == "__main__":
    main()
