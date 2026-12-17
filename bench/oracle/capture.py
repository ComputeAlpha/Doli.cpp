#!/usr/bin/env python3
"""Capture reference outputs from a running llama.cpp server.

For every case in eval/engine_prompts/prompts.jsonl:
  1. render chat messages with the model's own template (/apply-template),
  2. tokenize (/tokenize, specials parsed),
  3. greedy-decode n_predict tokens with the top-k pre-sampling logprobs
     at every generated position (/completion, prompt cache off).

For every string in eval/engine_prompts/tokenizer.jsonl, record token ids and
pieces with and without special-token parsing.

Output directory layout:
  run.json            server props, llama.cpp build, capture settings
  tokenizer.json      tokenizer cases
  generations/<id>.json

Standard library only.

  bench/oracle/capture.py --out eval/oracle/llamacpp-b12779
"""

import argparse
import hashlib
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

REPO = pathlib.Path(__file__).resolve().parents[2]
TOP_K = 10


def post(url, path, body, timeout=1800):
    req = urllib.request.Request(
        url + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{path} failed: HTTP {e.code}: {e.read().decode(errors='replace')}")


def get(url, path):
    with urllib.request.urlopen(url + path, timeout=30) as r:
        return json.load(r)


def wait_ready(url, timeout_s):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if get(url, "/health").get("status") == "ok":
                return
        except (urllib.error.URLError, ConnectionError, json.JSONDecodeError):
            pass
        time.sleep(2)
    raise SystemExit(f"server at {url} not ready after {timeout_s}s")


def expand_long(spec):
    """Builds long inputs deterministically from repo files (see prompts.jsonl)."""
    text = (REPO / spec["file"]).read_text()
    parts = [text] * spec.get("repeat", 1)
    if "needle" in spec:
        parts.insert(len(parts) // 2, spec["needle"])
    return "\n\n".join(parts)


def render_messages(case):
    msgs = []
    for m in case["messages"]:
        m = dict(m)
        if isinstance(m.get("content"), dict) and "long" in m["content"]:
            long = m["content"]["long"]
            m["content"] = long.get("prefix", "") + expand_long(long) + long.get("suffix", "")
        msgs.append(m)
    return msgs


def prompt_text(url, case):
    if case["kind"] == "raw":
        return case["text"]
    body = {"messages": render_messages(case)}
    if "tools" in case:
        body["tools"] = case["tools"]
    kwargs = {k: case[k] for k in ("reasoning_effort", "enable_thinking") if k in case}
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    return post(url, "/apply-template", body)["prompt"]


def capture_generation(url, case, seed):
    text = prompt_text(url, case)
    tokens = post(url, "/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]
    t0 = time.time()
    res = post(
        url,
        "/completion",
        {
            "prompt": tokens,
            "n_predict": case["n_predict"],
            "temperature": 0.0,
            "top_k": 1,
            "samplers": ["top_k"],
            "seed": seed,
            "n_probs": TOP_K,
            "post_sampling_probs": False,
            "cache_prompt": False,
            "return_tokens": True,
            "ignore_eos": False,
        },
    )
    elapsed = time.time() - t0
    steps = []
    for p in res.get("completion_probabilities", []):
        steps.append(
            {
                "id": p["id"],
                "token": p["token"],
                "logprob": p["logprob"],
                "top": [[t["id"], t["logprob"]] for t in p["top_logprobs"]],
            }
        )
    return {
        "id": case["id"],
        "case": case,
        "prompt_text": text,
        "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "prompt_tokens": tokens,
        "n_prompt_tokens": len(tokens),
        "output_tokens": res.get("tokens", [s["id"] for s in steps]),
        "output_text": res["content"],
        "stop_type": res.get("stop_type"),
        "steps": steps,
        "timings": res.get("timings"),
        "wall_seconds": round(elapsed, 3),
    }


def capture_tokenizer(url, cases):
    out = []
    for c in cases:
        rec = {"id": c["id"], "text": c["text"]}
        for special in (False, True):
            r = post(url, "/tokenize", {"content": c["text"], "add_special": False,
                                        "parse_special": special, "with_pieces": True})
            key = "parse_special" if special else "plain"
            rec[key] = {
                "ids": [t["id"] for t in r["tokens"]],
                "pieces": [t["piece"] for t in r["tokens"]],
            }
        detok = post(url, "/detokenize", {"tokens": rec["plain"]["ids"]})["content"]
        rec["plain_roundtrip_ok"] = detok == c["text"]
        out.append(rec)
    return out


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip() and not line.startswith("//")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8099")
    ap.add_argument("--prompts", default=str(REPO / "eval/engine_prompts"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", help="case ids to capture (default: all)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--wait", type=int, default=600, help="seconds to wait for the server")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    (out / "generations").mkdir(parents=True, exist_ok=True)
    prompts = pathlib.Path(args.prompts)

    wait_ready(args.server, args.wait)
    props = get(args.server, "/props")
    run = {
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "server": args.server,
        "build_info": props.get("build_info"),
        "model_path": props.get("model_path"),
        "n_ctx": props.get("default_generation_settings", {}).get("n_ctx"),
        "top_k_logprobs": TOP_K,
        "seed": args.seed,
        "sampling": "greedy (top_k=1, temperature 0), pre-sampling logprobs",
    }
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")

    tok_cases = load_jsonl(prompts / "tokenizer.jsonl")
    if not args.only:
        tok = capture_tokenizer(args.server, tok_cases)
        (out / "tokenizer.json").write_text(json.dumps(tok, indent=1, ensure_ascii=False) + "\n")
        bad = [t["id"] for t in tok if not t["plain_roundtrip_ok"]]
        print(f"tokenizer: {len(tok)} cases, round-trip failures: {bad or 'none'}")

    for case in load_jsonl(prompts / "prompts.jsonl"):
        if args.only and case["id"] not in args.only:
            continue
        rec = capture_generation(args.server, case, args.seed)
        (out / "generations" / f"{case['id']}.json").write_text(
            json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
        t = rec["timings"] or {}
        print(f"{case['id']:<22} prompt {rec['n_prompt_tokens']:>6}  out {len(rec['output_tokens']):>4}  "
              f"pp {t.get('prompt_per_second', 0):8.1f} t/s  tg {t.get('predicted_per_second', 0):6.1f} t/s  "
              f"stop={rec['stop_type']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
