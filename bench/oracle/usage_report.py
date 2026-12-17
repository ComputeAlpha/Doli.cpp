#!/usr/bin/env python3
"""Summarise routed-expert usage from bench/oracle/expert_usage.cpp (spec qwen4 6.2, 15).

Question: if the most used experts stay in VRAM and the rest run from host RAM,
what share of decode accesses lands on a cold expert? Uniform routing gives
1 - f for a resident fraction f; the measured share is lower if usage is
concentrated.

The ranking is per layer (each layer keeps its own top experts) over the
counts of prefill and decode tokens (--rank picks one or both). Two figures
per fraction:

  in-sample   ranked and scored on the same prompts (optimistic)
  held-out    leave one prompt out: rank on the others, score the held-out
              prompt's decode accesses, summed over prompts

Prefill counts skip the last layer: llama.cpp runs it only on the rows that
produce output.

  bench/oracle/usage_report.py usage.json [--layers 16-39] [--json out.json]

Standard library only.
"""

import argparse
import json
import math


def parse_layers(spec, n_layer):
    if not spec:
        return list(range(n_layer))
    lo, hi = spec.split("-")
    return list(range(int(lo), int(hi) + 1))


def counts(prompts, phase, layers, n_layer):
    out = {l: [0] * len(prompts[0][phase][0]) for l in layers}
    for p in prompts:
        for l in layers:
            if phase == "prefill" and l == n_layer - 1:
                continue
            for e, c in enumerate(p[phase][l]):
                out[l][e] += c
    return out


RANK = "both"  # which tokens rank the experts: prefill, decode or both


def rank_counts(prompts, layers, n_layer):
    pre = counts(prompts, "prefill", layers, n_layer)
    dec = counts(prompts, "decode", layers, n_layer)
    wp, wd = {"both": (1, 1), "prefill": (1, 0), "decode": (0, 1)}[RANK]
    return {l: [wp * a + wd * b for a, b in zip(pre[l], dec[l])] for l in layers}


def cold_share(rank, score, frac):
    """Share of the score's accesses on experts outside each layer's top frac."""
    total = cold = 0
    for l, r in rank.items():
        n = len(r)
        keep = round(frac * n)
        # stable: ties broken by expert id
        order = sorted(range(n), key=lambda e: (-r[e], e))
        resident = set(order[:keep])
        for e, c in enumerate(score[l]):
            total += c
            if e not in resident:
                cold += c
    return cold / total if total else 0.0


def entropy_eff(c):
    s = sum(c)
    if not s:
        return 0.0
    h = -sum(x / s * math.log(x / s) for x in c if x)
    return math.exp(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("usage")
    ap.add_argument("--layers", help="range a-b (default: all)")
    ap.add_argument("--rank", choices=["both", "prefill", "decode"], default="both",
                    help="tokens whose routing ranks the experts")
    ap.add_argument("--json")
    args = ap.parse_args()
    global RANK
    RANK = args.rank

    d = json.load(open(args.usage))
    n_layer, n_exp, k = d["n_layer"], d["n_expert"], d["k"]
    prompts = d["prompts"]
    layers = parse_layers(args.layers, n_layer)
    n_dec = sum(p["decode_tokens"] for p in prompts)
    n_pre = sum(p["prefill_tokens"] for p in prompts)
    print(f"{len(prompts)} prompts, {n_pre} prefill and {n_dec} decode tokens; layers {layers[0]}-{layers[-1]}")

    full = rank_counts(prompts, layers, n_layer)
    dec_all = counts(prompts, "decode", layers, n_layer)

    fracs = [0.5, 0.6, 0.7, 0.75, 0.8, 0.9]
    rows = []
    print(f"\n{'resident':>9} {'uniform':>8} {'in-sample':>10} {'held-out':>9}   (cold share of decode accesses)")
    for f in fracs:
        ins = cold_share(full, dec_all, f)
        tot_cold = tot = 0.0
        for i, p in enumerate(prompts):
            others = prompts[:i] + prompts[i + 1:]
            r = rank_counts(others, layers, n_layer)
            sc = counts([p], "decode", layers, n_layer)
            t = sum(sum(v) for v in sc.values())
            tot_cold += cold_share(r, sc, f) * t
            tot += t
        held = tot_cold / tot if tot else 0.0
        rows.append({"resident": f, "uniform": 1 - f, "in_sample": ins, "held_out": held})
        print(f"{f:9.0%} {1 - f:8.1%} {ins:10.1%} {held:9.1%}")

    eff = [entropy_eff(full[l]) for l in layers]
    print(f"\neffective experts per layer (exp of entropy, of {n_exp}): "
          f"min {min(eff):.0f}, median {sorted(eff)[len(eff) // 2]:.0f}, max {max(eff):.0f}")
    never = sum(1 for l in layers for c in full[l] if c == 0)
    print(f"experts never selected: {never} of {len(layers) * n_exp}")

    if args.json:
        json.dump({"layers": [layers[0], layers[-1]], "prompts": len(prompts),
                   "prefill_tokens": n_pre, "decode_tokens": n_dec, "cold_share": rows,
                   "effective_experts": eff, "never_selected": never}, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
