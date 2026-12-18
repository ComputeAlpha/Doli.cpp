#!/usr/bin/env python3
"""Engine soak over IPC (Phase 1 gate: 1 hour, no leak).

Starts nothing itself: point it at running `doli-engine --role llm` and
`--role aux` sockets and give their PIDs. For DURATION seconds it drives a mix
of work and samples the processes every INTERVAL seconds:

  llm:  multi-turn chats with prefix reuse (some with an image), cancels mid-
        stream, long prompts (~10K tokens), tool calls, and a mode switch
        (Inkling 32k <-> 64k, Qwen4 64k <-> 256k) every MODE_EVERY seconds;
        on Qwen4 (hello `chat_format`, Q6) the chats go through `messages`
        with structured events, tool calls get a second turn with the tool's
        answer, and "diverge" turns change the question after a fixed system
        prompt and tool list (rewind to the snapshot at `prefix_ends`);
  aux:  embed and rerank batches from a second thread (optional).

Samples (CSV): time, RSS and fd count per engine, device memory per engine
(nvidia-smi), counters. A summary JSON compares the first and last 10 minutes
after warm-up. Usage:

  soak.py --llm SOCK --llm-pid PID --aux SOCK --aux-pid PID --image FILE.ppm \
          --duration 3600 --out DIR
"""
import argparse, base64, json, os, random, socket, struct, subprocess, sys, threading, time


class Conn:
    def __init__(self, path):
        self.s = socket.socket(socket.AF_UNIX)
        self.s.connect(path)
        self.next_id = 0

    def send(self, m):
        b = json.dumps(m).encode()
        self.s.sendall(struct.pack('<I', len(b)) + b)

    def recv(self):
        def exact(n):
            b = b''
            while len(b) < n:
                c = self.s.recv(n - len(b))
                if not c:
                    raise ConnectionError('engine closed the connection')
                b += c
            return b
        n = struct.unpack('<I', exact(4))[0]
        return json.loads(exact(n))

    def call(self, m):
        self.next_id += 1
        m['id'] = self.next_id
        self.send(m)
        while True:
            r = self.recv()
            if r.get('id') == m['id'] and r['type'] in ('result', 'error', 'hello', 'pong'):
                return r


def read_ppm(path):
    with open(path, 'rb') as f:
        data = f.read()
    parts, pos = [], 0
    while len(parts) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b'#':
            pos = data.index(b'\n', pos)
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        parts.append(data[pos:end])
        pos = end
    pos += 1
    w, h = int(parts[1]), int(parts[2])
    return {'width': w, 'height': h, 'rgb': base64.b64encode(data[pos:pos + 3 * w * h]).decode()}


def proc_stats(pid):
    # Anonymous memory is what leaks; file-backed RSS (the mmapped model)
    # grows as new pages are touched and is reported separately.
    rss = anon = 0
    with open(f'/proc/{pid}/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                rss = int(line.split()[1]) // 1024
            elif line.startswith('RssAnon:'):
                anon = int(line.split()[1]) // 1024
    fds = len(os.listdir(f'/proc/{pid}/fd'))
    return rss, anon, fds


def card_mem():
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout
    return [int(line.split(',')[1]) for line in out.strip().splitlines()]


def gpu_mem():
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout
    mem = {}
    for line in out.strip().splitlines():
        p, m = [x.strip() for x in line.split(',')]
        mem[int(p)] = mem.get(int(p), 0) + int(m)
    return mem


TOPICS = ['the history of the printing press', 'how a heat pump works', 'writing a binary search in C++',
          'the difference between TCP and UDP', 'a short poem about rain', 'how vaccines train the immune system',
          'the rules of chess castling', 'why the sky is blue', 'a recipe for lentil soup',
          'how to read a Kaplan-Meier curve']
TOOLS = [{"type": "function", "function": {"name": "rag_search", "description": "Search the user's documents.",
          "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]


class Counters:
    def __init__(self):
        self.lock = threading.Lock()
        self.c = {}

    def add(self, k, n=1):
        with self.lock:
            self.c[k] = self.c.get(k, 0) + n

    def snap(self):
        with self.lock:
            return dict(self.c)


def generate(conn, req, counters, cancel_after=None):
    conn.next_id += 1
    rid = conn.next_id
    req = dict(req, type='generate', id=rid)
    conn.send(req)
    n = 0
    while True:
        m = conn.recv()
        if m.get('id') != rid and not (m['type'] == 'result' and m.get('cancelled') is not None):
            continue
        if m['type'] in ('token', 'delta'):
            n += 1
            if cancel_after is not None and n == cancel_after:
                conn.next_id += 1
                conn.send({'type': 'cancel', 'id': conn.next_id, 'target': rid})
        elif m['type'] == 'done':
            counters.add('generate')
            counters.add('tokens_out', len(m['output']))
            counters.add('reused_tokens', m.get('reused_tokens', 0))
            counters.add('stop_' + m['stop_reason'])
            if m.get('reused_from'):
                counters.add('reused_from_' + m['reused_from'])
            for c in m.get('message', {}).get('tool_calls', []):
                counters.add('tool_calls_valid' if c.get('valid') else 'tool_calls_invalid')
            return m
        elif m['type'] == 'error':
            counters.add('error_' + m['code'])
            return m


state = {'mode': '?'}


def other_mode(hello, mode):
    """The mode the soak switches to and back from."""
    names = [m['name'] for m in hello.get('modes', [])] or ['32k', '64k']
    if hello.get('chat_format') == 'qwen4':
        names = [n for n in names if n in ('64k', '256k')]
    else:
        names = [n for n in names if n in ('32k', '64k')]
    rest = [n for n in names if n != mode]
    return rest[0] if rest else mode


def qwen4_loop(args, conn, hello, stop, counters, log):
    image = read_ppm(args.image) if args.image and hello.get('capabilities', {}).get('vision') else None
    long_text = ' '.join(f'Paragraph {i}: ' + random.choice(TOPICS) + ' is discussed here at length.' * 6
                         for i in range(220))
    rng = random.Random(1)
    mode = hello['mode']
    start_mode = mode
    last_switch = time.time()
    system = {'role': 'system', 'content': 'You are a helpful assistant. Answer briefly.'}
    while not stop.is_set():
        if time.time() - last_switch > args.mode_every:
            mode = other_mode(hello, mode) if mode == start_mode else start_mode
            r = conn.call({'type': 'set_mode', 'mode': mode})
            counters.add('set_mode' if r['type'] == 'result' else 'error_set_mode')
            state['mode'] = mode
            log(f'set_mode {mode}: {r.get("load_s", r)}')
            last_switch = time.time()
            continue
        kind = rng.choices(['chat', 'image', 'cancel', 'long', 'tool', 'diverge'],
                           [5, 1 if image else 0, 2, 1, 2, 2])[0]
        sampling = {'temperature': rng.choice([0.0, 0.7]), 'top_p': 0.95, 'seed': rng.randrange(1 << 30)}
        effort = rng.choice(['off', 'low'])
        base = {'reasoning_effort': effort, 'events': 'structured', 'sampling': sampling}
        if kind in ('chat', 'image'):
            msgs = [system]
            for turn in range(rng.randint(2, 4)):
                content = f'Tell me about {rng.choice(TOPICS)}. Keep it short.'
                req = dict(base, max_tokens=rng.randint(16, 200))
                if kind == 'image' and turn == 0:
                    content = [{'type': 'image'}, {'type': 'text', 'text': 'What is in this image?'}]
                if kind == 'image':
                    req['images'] = [image]  # resent each turn, as a client does
                msgs.append({'role': 'user', 'content': content})
                m = generate(conn, dict(req, messages=msgs), counters)
                if m['type'] != 'done':
                    break
                msgs.append({'role': 'assistant', 'content': m['message']['text'] or 'x'})
                if turn > 0:
                    counters.add('reuse_turns')
                    counters.add('reuse_hits' if m.get('reused_tokens', 0) > 0 else 'reuse_misses')
            counters.add('chat_' + kind)
        elif kind == 'cancel':
            generate(conn, dict(base, messages=[{'role': 'user', 'content': 'Write a long essay on ' +
                                                 rng.choice(TOPICS)}], max_tokens=400),
                     counters, cancel_after=rng.randint(1, 40))
        elif kind == 'long':
            generate(conn, dict(base, messages=[{'role': 'user', 'content': long_text + '\nSummarise in one line.'}],
                                reasoning_effort='off', max_tokens=32), counters)
            counters.add('long')
        elif kind == 'tool':
            msgs = [system, {'role': 'user', 'content': 'Use the tool to find my notes about ' + rng.choice(TOPICS)}]
            m = generate(conn, dict(base, messages=msgs, tools=TOOLS, max_tokens=300), counters)
            calls = m.get('message', {}).get('tool_calls', []) if m['type'] == 'done' else []
            if calls and calls[0].get('valid'):
                msgs.append({'role': 'assistant', 'content': m['message']['text'],
                             'tool_calls': [{'type': 'function', 'function': {'name': calls[0]['name'],
                                                                              'arguments': calls[0]['arguments']}}]})
                msgs.append({'role': 'tool', 'content': 'Found 2 notes: "' + rng.choice(TOPICS) + '" (2024), "misc".'})
                m2 = generate(conn, dict(base, messages=msgs, tools=TOOLS, max_tokens=200), counters)
                counters.add('tool_followups')
                counters.add('reuse_hits' if m2.get('reused_tokens', 0) > 0 else 'reuse_misses')
            counters.add('tool')
        else:
            # Same system prompt and tools, another question: the engine
            # resumes from its snapshot at the end of the stable part.
            msgs = [system, {'role': 'user', 'content': 'In one sentence: ' + rng.choice(TOPICS)}]
            m = generate(conn, dict(base, messages=msgs, tools=TOOLS, max_tokens=48), counters)
            counters.add('diverge')
            counters.add('diverge_hits' if m.get('reused_tokens', 0) > 0 else 'diverge_misses')


def llm_loop(args, stop, counters, log):
    conn = Conn(args.llm)
    hello = conn.call({'type': 'hello'})
    if hello.get('chat_format') == 'qwen4':
        state['mode'] = hello['mode']
        return qwen4_loop(args, conn, hello, stop, counters, log)
    image = read_ppm(args.image) if args.image else None
    long_text = ' '.join(f'Paragraph {i}: ' + random.choice(TOPICS) + ' is discussed here at length.' * 6
                         for i in range(220))
    rng = random.Random(1)
    mode = hello['mode']
    state['mode'] = mode
    close = conn.call({'type': 'tokenize', 'text': '<|end_message|><|content_model_end_sampling|>',
                       'special': True})['tokens']
    last_switch = time.time()
    while not stop.is_set():
        if time.time() - last_switch > args.mode_every:
            mode = '64k' if mode == '32k' else '32k'
            r = conn.call({'type': 'set_mode', 'mode': mode})
            counters.add('set_mode' if r['type'] == 'result' else 'error_set_mode')
            state['mode'] = mode
            log(f'set_mode {mode}: {r.get("load_s", r)}')
            last_switch = time.time()
            continue
        kind = rng.choices(['chat', 'image', 'cancel', 'long', 'tool'], [5, 1, 2, 1, 1])[0]
        sampling = {'temperature': rng.choice([0.0, 0.7]), 'top_p': 0.95, 'seed': rng.randrange(1 << 30)}
        if kind in ('chat', 'image'):
            # Token-level chat, the recipe of docs/contracts/ipc.md: next prompt =
            # previous prompt + output (+ turn close) + the new turn's tokens.
            msgs, images, held = [], [], None
            for turn in range(rng.randint(2, 4)):
                content = f'Tell me about {rng.choice(TOPICS)}. Keep it short.'
                if kind == 'image' and turn == 0:
                    content = [{'type': 'image'}, {'type': 'text', 'text': 'What is in this image?'}]
                    images = [image]
                msgs.append({'role': 'user', 'content': content})
                full = conn.call({'type': 'render', 'messages': msgs, 'reasoning_effort': 'none'})['tokens']
                if held is None:
                    prompt = full
                else:
                    base = conn.call({'type': 'render', 'messages': msgs[:-1], 'reasoning_effort': 'none'})['tokens']
                    if full[:len(base)] != base:
                        raise RuntimeError('chat template is not append-only')
                    prompt = held + full[len(base):]
                req = {'prompt': prompt, 'max_tokens': rng.randint(16, 160), 'sampling': sampling}
                if images:
                    req['images'] = images
                m = generate(conn, req, counters)
                if m['type'] != 'done':
                    break
                held = prompt + m['output'] + (close if m['stop_reason'] != 'stop' else [])
                msgs.append({'role': 'assistant', 'content': 'x'})
                if turn > 0:
                    counters.add('reuse_turns')
                    counters.add('reuse_hits' if m.get('reused_tokens', 0) > 0 else 'reuse_misses')
            counters.add('chat_' + kind)
        elif kind == 'cancel':
            generate(conn, {'messages': [{'role': 'user', 'content': 'Write a long essay on ' + rng.choice(TOPICS)}],
                            'max_tokens': 400, 'sampling': sampling}, counters, cancel_after=rng.randint(1, 40))
        elif kind == 'long':
            generate(conn, {'messages': [{'role': 'user', 'content': long_text + '\nSummarise in one line.'}],
                            'reasoning_effort': 'none', 'max_tokens': 32, 'sampling': sampling}, counters)
            counters.add('long')
        else:
            generate(conn, {'messages': [{'role': 'user', 'content': 'Find my notes about ' + rng.choice(TOPICS)}],
                            'tools': TOOLS, 'reasoning_effort': 'none', 'max_tokens': 96, 'sampling': sampling},
                     counters)
            counters.add('tool')


def aux_loop(args, stop, counters):
    conn = Conn(args.aux)
    rng = random.Random(2)
    docs = [f'{t}. ' * rng.randint(5, 60) for t in TOPICS]
    while not stop.is_set():
        if rng.random() < 0.6:
            r = conn.call({'type': 'embed', 'texts': rng.sample(docs, rng.randint(1, 8))})
            counters.add('embed' if r['type'] == 'result' else 'error_embed')
        else:
            r = conn.call({'type': 'rerank', 'query': rng.choice(TOPICS), 'documents': rng.sample(docs, 6)})
            counters.add('rerank' if r['type'] == 'result' else 'error_rerank')
        time.sleep(rng.uniform(0.0, 2.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', required=True)
    ap.add_argument('--llm-pid', type=int, required=True)
    ap.add_argument('--aux')
    ap.add_argument('--aux-pid', type=int)
    ap.add_argument('--image')
    ap.add_argument('--duration', type=float, default=3600)
    ap.add_argument('--interval', type=float, default=30)
    ap.add_argument('--mode-every', type=float, default=1200)
    ap.add_argument('--warmup', type=float, default=600)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, 'soak.log'), 'a')

    def log(msg):
        logf.write(f'{time.strftime("%H:%M:%S")} {msg}\n')
        logf.flush()

    counters, stop, failures = Counters(), threading.Event(), []

    def guarded(fn, *a):
        try:
            fn(*a)
        except Exception as e:  # noqa: BLE001 - a soak records every failure
            failures.append(f'{fn.__name__}: {e!r}')
            log(f'FAILED {fn.__name__}: {e!r}')
            stop.set()

    threads = [threading.Thread(target=guarded, args=(llm_loop, args, stop, counters, log))]
    if args.aux:
        threads.append(threading.Thread(target=guarded, args=(aux_loop, args, stop, counters)))
    for t in threads:
        t.start()
    t0 = time.time()
    samples = []
    with open(os.path.join(args.out, 'samples.csv'), 'w') as csv:
        csv.write('t,mode,llm_rss_mib,llm_anon_mib,llm_fds,llm_vram_mib,card0_mib,card1_mib,aux_rss_mib,aux_anon_mib,aux_fds,generate,'
                  'tokens_out,embed,rerank\n')
        while time.time() - t0 < args.duration and not stop.is_set():
            time.sleep(args.interval)
            lr, la, lf = proc_stats(args.llm_pid)
            ar, aa, af = proc_stats(args.aux_pid) if args.aux_pid else (0, 0, 0)
            vram = gpu_mem().get(args.llm_pid, 0)
            cards = card_mem() + [0, 0]
            c = counters.snap()
            s = dict(t=round(time.time() - t0), mode=state['mode'], llm_rss=lr, llm_anon=la, llm_fds=lf, llm_vram=vram, card0=cards[0], card1=cards[1], aux_rss=ar, aux_anon=aa, aux_fds=af,
                     generate=c.get('generate', 0), tokens_out=c.get('tokens_out', 0),
                     embed=c.get('embed', 0), rerank=c.get('rerank', 0))
            samples.append(s)
            csv.write(','.join(str(v) for v in s.values()) + '\n')
            csv.flush()
    stop.set()
    for t in threads:
        t.join(timeout=120)

    # Leak check: the first and last 10 minutes after warm-up, in the same
    # context mode (device memory depends on it). Use --mode-every 1200 with a
    # 3600 s run so both windows fall in the starting mode.
    start_mode = samples[0]['mode'] if samples else '?'

    def window(a, b, same_mode=True):
        w = [s for s in samples if a <= s['t'] < b and (not same_mode or s['mode'] == start_mode)]
        keys = ('llm_rss', 'llm_anon', 'llm_fds', 'llm_vram', 'card0', 'card1', 'aux_rss', 'aux_anon', 'aux_fds')
        return {k: max(s[k] for s in w) for k in keys} if w else {}

    end = samples[-1]['t'] if samples else 0
    summary = {'duration_s': end, 'counters': counters.snap(), 'failures': failures,
               'first_window_max': window(args.warmup, args.warmup + 600),
               'last_window_max': window(end - 600, end + 1),
               'peak': window(0, end + 1, same_mode=False)}
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
