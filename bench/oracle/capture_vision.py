#!/usr/bin/env python3
"""Capture greedy generations with an image from a llama.cpp server started
with the vision projector (bench/oracle/run_llamacpp.sh --mmproj FILE).

For every case in eval/engine_prompts/vision.jsonl: the chat is rendered by
the server (/apply-template, reasoning effort none), the image goes in as a
lossless PNG of eval/vision/images/<image>.ppm, and the completion is greedy
with top-k log-probabilities at each position (as capture.py).

Output: <out>/vision_generations.json. Needs Pillow for the PNG.

  bench/oracle/capture_vision.py --url http://127.0.0.1:8099 --out eval/oracle/llamacpp-b12779
"""

import argparse
import base64
import io
import json
import pathlib
import re

from PIL import Image

from capture import REPO, TOP_K, get, load_jsonl, post, wait_ready



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    # Qwen4 (Q6): --effort off (its template's value for no reasoning).
    ap.add_argument("--effort", default="none", help="chat_template_kwargs.reasoning_effort")
    a = ap.parse_args()
    wait_ready(a.url, 600)
    props = get(a.url, "/props")
    cases = load_jsonl(REPO / "eval" / "engine_prompts" / "vision.jsonl")
    out = {"build": props.get("build_info"), "effort": a.effort, "cases": []}
    kwargs = {"reasoning_effort": a.effort}
    if a.effort == "off":
        kwargs["enable_thinking"] = False  # the server turns thinking on by default
    for c in cases:
        buf = io.BytesIO()
        Image.open(REPO / "eval" / "vision" / "images" / f"{c['image']}.ppm").save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                              {"type": "text", "text": c["text"]}]}]
        # The template text with the server's media marker where the image goes.
        text = post(a.url, "/apply-template",
                    {"messages": msgs, "chat_template_kwargs": kwargs})["prompt"]
        # The server's media marker (random per server start) marks the image.
        if len(re.findall(r"<__media_\w+__>", text)) != 1:
            raise SystemExit(f"expected one media marker in the rendered prompt: {text!r}")
        # b13415: /apply-template draws its own random marker; /completion
        # expects the server's (/props media_marker).
        if props.get("media_marker"):
            text = re.sub(r"<__media_\w+__>", props["media_marker"], text)
        res = post(a.url, "/completion", {
            "prompt": {"prompt_string": text, "multimodal_data": [base64.b64encode(buf.getvalue()).decode()]},
            "n_predict": c["n_predict"], "temperature": 0.0, "top_k": 1, "samplers": ["top_k"],
            "n_probs": TOP_K, "post_sampling_probs": False, "cache_prompt": False, "return_tokens": True,
        })
        steps = [{"id": p["id"], "token": p["token"], "logprob": p["logprob"],
                  "top": [[t["id"], t["logprob"]] for t in p["top_logprobs"]]}
                 for p in res.get("completion_probabilities", [])]
        out["cases"].append({"id": c["id"], "image": c["image"], "text": c["text"],
                             "prompt_text": re.sub(r"<__media_\w+__>", "<__media__>", text),
                             "n_prompt_tokens": res.get("timings", {}).get("prompt_n"),
                             "output_text": res["content"], "steps": steps})
        print(c["id"], repr(res["content"][:100]))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "vision_generations.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
