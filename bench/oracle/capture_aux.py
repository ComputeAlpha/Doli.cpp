#!/usr/bin/env python3
"""Capture reference outputs of the aux models from two running llama.cpp servers.

  embedding server:  llama-server -m Qwen3-Embedding-0.6B-Q8_0.gguf --embedding --pooling last
  reranker server:   llama-server -m qwen3-reranker-0.6b-q8_0.gguf --reranking

For eval/engine_prompts/aux.jsonl:
  embed cases   token ids (add_special) and the normalised embedding,
  rerank cases  token ids of each formatted pair and the score.
For eval/engine_prompts/tokenizer.jsonl: Qwen3 token ids with and without
special-token parsing.

Output: <out>/qwen3.json. Standard library only.

  bench/oracle/capture_aux.py --embed http://127.0.0.1:8101 --rerank http://127.0.0.1:8102 \\
      --out eval/oracle/llamacpp-b12779
"""

import argparse
import json
import pathlib
import sys
import time

from capture import REPO, get, load_jsonl, post, wait_ready


def expand(case):
    if "long" in case:
        spec = case["long"]
        return (REPO / spec["file"]).read_text()[: spec["max_chars"]]
    return case["text"]


def tokens(url, text, add_special, parse_special):
    r = post(url, "/tokenize", {"content": text, "add_special": add_special, "parse_special": parse_special})
    return r["tokens"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embed", default="http://127.0.0.1:8101")
    ap.add_argument("--rerank", default="http://127.0.0.1:8102")
    ap.add_argument("--prompts", default=str(REPO / "eval/engine_prompts"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--wait", type=int, default=300)
    args = ap.parse_args()

    wait_ready(args.embed, args.wait)
    wait_ready(args.rerank, args.wait)
    prompts = pathlib.Path(args.prompts)
    out = {
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "build_info": get(args.embed, "/props").get("build_info"),
        "embed_model": get(args.embed, "/props").get("model_path"),
        "rerank_model": get(args.rerank, "/props").get("model_path"),
        "tokenizer": [],
        "embed": [],
        "rerank": [],
    }
    for c in load_jsonl(prompts / "tokenizer.jsonl"):
        out["tokenizer"].append({
            "id": c["id"],
            "text": c["text"],
            "plain": tokens(args.embed, c["text"], False, False),
            "parse_special": tokens(args.embed, c["text"], False, True),
        })
    for c in load_jsonl(prompts / "aux.jsonl"):
        if c["kind"] == "embed":
            text = expand(c)
            r = post(args.embed, "/embedding", {"content": text, "embd_normalize": 2})
            emb = r[0]["embedding"]
            if isinstance(emb[0], list):  # one vector per sequence
                emb = emb[0]
            out["embed"].append({
                "id": c["id"],
                "text": text,
                "tokens": tokens(args.embed, text, True, True),
                "embedding": [round(v, 7) for v in emb],
            })
        else:
            r = post(args.rerank, "/rerank", {"query": c["query"], "documents": c["documents"], "top_n": len(c["documents"])})
            scores = [None] * len(c["documents"])
            for item in r["results"]:
                scores[item["index"]] = item["relevance_score"]
            out["rerank"].append({"id": c["id"], "query": c["query"], "documents": c["documents"], "scores": scores})
    path = pathlib.Path(args.out) / "qwen3.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {path}: {len(out['tokenizer'])} tokenizer, {len(out['embed'])} embed, {len(out['rerank'])} rerank cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
