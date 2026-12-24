#!/usr/bin/env python3
"""Mode-switch-only soak (qwen4 spec Q7, Q6 finding): does VRAM stack up
over repeated `set_mode` round trips?

Starts nothing: point it at a running LLM engine's socket and pid. Each round
trip switches to --other and back to the engine's starting mode. After each
switch it runs one short generation (so every buffer of the mode is touched),
then samples the engine's VRAM (nvidia-smi, per process) and both cards. A
leak shows as the starting-mode samples climbing round after round; a cache
that settles shows as a step after the first round trip, then flat.

  doli-engine --role llm --socket S --model M --mode 256k &
  bench/soak/mode_switch.py --llm S --llm-pid PID --other 64k --rounds 12 --out out.csv
"""
import argparse, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from soak import Conn, Counters, card_mem, generate, gpu_mem  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', required=True)
    ap.add_argument('--llm-pid', type=int, required=True)
    ap.add_argument('--other', required=True, help='the mode to switch to and back from')
    ap.add_argument('--rounds', type=int, default=12)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    conn = Conn(args.llm)
    hello = conn.call({'type': 'hello'})
    start = hello['mode']
    counters = Counters()
    req = {'messages': [{'role': 'user', 'content': 'Name three rivers in Europe, one line each.'}],
           'max_tokens': 48, 'events': 'structured', 'sampling': {'temperature': 0.0}}
    if 'reasoning' in hello.get('capabilities', {}):
        vals = hello['capabilities']['reasoning'].get('values', [])
        if 'off' in vals:
            req['reasoning_effort'] = 'off'

    def sample(rnd, mode, load_s):
        time.sleep(2)  # let the allocator settle
        cards = card_mem()
        return dict(round=rnd, mode=mode, load_s=load_s, llm_vram=gpu_mem().get(args.llm_pid, 0),
                    card0=cards[0] if cards else 0, card1=cards[1] if len(cards) > 1 else 0)

    rows = []
    generate(conn, req, counters)
    rows.append(sample(0, start, 0.0))
    print(rows[-1], flush=True)
    for rnd in range(1, args.rounds + 1):
        for mode in (args.other, start):
            t0 = time.time()
            r = conn.call({'type': 'set_mode', 'mode': mode})
            if r['type'] != 'result':
                print('set_mode failed:', r, file=sys.stderr)
                return 1
            load_s = round(time.time() - t0, 1)
            g = generate(conn, req, counters)
            if g['type'] != 'done':
                print('generate failed:', g, file=sys.stderr)
                return 1
            rows.append(sample(rnd, mode, load_s))
            print(rows[-1], flush=True)

    with open(args.out, 'w') as f:
        keys = list(rows[0].keys())
        f.write(','.join(keys) + '\n')
        for r in rows:
            f.write(','.join(str(r[k]) for k in keys) + '\n')
    base = [r['llm_vram'] for r in rows if r['mode'] == start]
    other = [r['llm_vram'] for r in rows if r['mode'] == args.other]
    print(f'{start}: first {base[0]}, after round 1 {base[1]}, last {base[-1]} MiB; '
          f'{args.other}: first {other[0]}, last {other[-1]} MiB; counters {counters.snap()}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
