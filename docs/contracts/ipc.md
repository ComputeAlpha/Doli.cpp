# Engine IPC protocol (version 1)

Status: **frozen 2026-12-08 (M1.6)**; additive revision 2026-12-18 (Q6, section at the end). Producer: `doli-engine` (`engine/tools/doli_engine.cpp`, transport in `engine/ipc/`). Consumer: `doli-server` (Phase 2). Reference client: `doli-cli` (`engine/tools/doli_cli.cpp`). Spec: 5.8 (prefix reuse), 7.1 (processes).

Changes after the freeze are additive only: new optional request fields, new reply fields, new ops. Anything else raises `protocol` in `hello`.

## Transport

- **Socket:** a Unix stream socket. Each role has its own process and socket. Defaults: `$XDG_RUNTIME_DIR/doli-llm.sock` and `$XDG_RUNTIME_DIR/doli-aux.sock`, or `/tmp/doli-*.sock` when `XDG_RUNTIME_DIR` is unset. Override with `--socket PATH`.
- **Permissions:** the socket is created with mode 0600 (owner only).
- **Startup:** a stale socket file left by a crashed engine is removed. If another engine is listening on the path, the new one exits with status 5 without loading anything.
- **Frames:** each message is a 4-byte little-endian length followed by that many bytes of UTF-8 JSON. The JSON must be an object, and a frame may be at most 64 MiB.
- **Bad frames:** an oversized or non-object frame gets an `error` with code `bad_frame` and `id: null`, and the connection is then closed.
- **Concurrency:** any number of connections, served concurrently. Each message carries `type` (the operation) and an `id` chosen by the client (any JSON value). Every reply and event echoes that `id`.

## Engine lifecycle

| Phase | Behaviour |
|---|---|
| Start | Binds the socket, then loads the models. Connections made during the load are accepted once it is done. |
| Ready | `doli-engine: listening on PATH` on stderr. `hello` answers. |
| Jobs | One job at a time, first in first out (`generate`, `set_mode`, `embed`, `rerank`). Control ops (`hello`, `ping`, `status`, `cancel`, `tokenize`, `detokenize`, `render`, `shutdown`) are answered at once, also while a job runs. |
| Disconnect | Closing a connection cancels its running job and drops its queued jobs. |
| Shutdown | `shutdown` op, SIGTERM or SIGINT: the running job is cancelled (its `done` is sent), queued jobs get `done` with `cancelled`, the socket file is removed, exit 0. A signal that arrives during loading takes effect when loading finishes. |
| CUDA fault | The running job gets `error` `cuda_fault`, queued jobs get `done` `cancelled`, exit 4. The supervisor restarts the engine. |

**Exit status:**

| Status | Meaning |
|---|---|
| 0 | clean shutdown |
| 2 | usage error |
| 3 | load failure (missing file, bad mode, does not fit) |
| 4 | CUDA fault |
| 5 | socket error, or another engine is listening on the path |

**Measured restart times** (M1.6, start to first `pong`):

- LLM role, 64k mode, drafter: 3.56 s, the same after a `kill -9` (the stale socket is replaced).
- LLM role, 32k mode: 3.6 s.
- Aux role: 0.31 s.
- `set_mode` (rebuild in place): 3.5 s.

## Messages common to both roles

| Request `type` | Fields | Reply |
|---|---|---|
| `hello` | — | `{"type":"hello", "protocol":1, "role":"llm"\|"aux", "engine_build", "models":[…], "load_s", …role fields}` |
| `ping` | — | `{"type":"pong", "state":"idle"\|"busy", "queued":N, "active":<id or null>, "uptime_s"}` |
| `status` | — | `result` with the `hello` fields plus role state (below) |
| `cancel` | `target`: id of a request on the **same connection** | `result` with `cancelled`: `"active"`, `"queued"` or `null` (not found) |
| `tokenize` | `text`; `special` (bool, default false: control tokens are not parsed); aux only: `model`: `"embed"`\|`"rerank"` | `result` with `tokens` |
| `detokenize` | `tokens`; `special` (bool: render control tokens) | `result` with `text` (invalid UTF-8 replaced by U+FFFD) |
| `shutdown` | — | `result`, then the engine shuts down |

Replies to requests are `result` (or `hello` / `pong`) or `error`:

```json
{"type":"error", "id":…, "code":"bad_request", "message":"…"}
```

| Error code | When |
|---|---|
| `bad_request` | malformed or invalid fields |
| `unknown_op` | `type` not known for this role |
| `context_overflow` | the prompt does not fit the context |
| `cuda_fault` | CUDA error; the engine exits with status 4 |
| `internal` | anything else; the engine keeps running |
| `shutting_down` | a job was sent after shutdown began |
| `bad_frame` | unreadable frame; the connection is closed |

## LLM role

`hello` adds `mode`, `max_ctx`, `drafter` (bool), `eos` (token id), `vision` (bool) and `tier_b_every` (the `--tier-b` rate, added 2026-12-09). `status` also adds `global_kv`, `ubatch`, `resident_tokens` (tokens the session holds for prefix reuse), `plan` (the placement plan JSON, see `telemetry.md`) and `last_load_s`.

### `render`

`messages` (OpenAI-style chat messages); optional `tools` and `reasoning_effort` (`"none"` … `"max"` or a number in [0, 0.99]). Reply: `result` with `text` (the chat template output) and `tokens`.

- An image content part (`{"type":"image"}`, also `input_image`, `image_url`) renders as `<|content_image|><|unused_200054|>`. Its pixels are not part of `render`.
- `tokens` are the template's structure as control tokens and the content as text: text in a message, name, tool argument or tool declaration that spells a control token (a document quoting `<|end_message|>`, say) is encoded as text, never as the control token. `tokens` are therefore not `tokenize(text, special: true)` when the content holds such text; a client that builds prompts from `text` loses this (fixed 2026-12-11). The same holds for `generate` with `messages`.
- The template does not add a generation prompt: the model opens its own turn.

### `generate` (job)

| Field | Meaning |
|---|---|
| `prompt` | token ids, **or** |
| `messages` (+ `tools`, `reasoning_effort`) | rendered with the chat template |
| `images` | `[{"width", "height", "rgb"}]`: 8-bit RGB, rows top to bottom, base64. One per image placeholder (`<|unused_200054|>`) in the prompt, in order; at most 8. |
| `sampling` | `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `penalty_last_n`, `seed` |
| `max_tokens` | default 256 |
| `stop` | token ids that end the run; default `[eos]`. The stop token is part of the output. |
| `reuse_prefix` | default true (see "Prefix reuse") |
| `grammar` | `"tool_calls"` forces the tool-call constraint; `"none"` turns it off. Default: on when `tools` is non-empty. |

Events, in order:

1. `{"type":"started", "prompt_tokens", "queue_ms"}`. When images are present it adds `image_tokens` and `vision_ms`. `prompt_tokens` counts image rows.
2. `{"type":"token", "token", "text"}` for every output token. `text` is the UTF-8 that becomes complete with this token, with control tokens rendered as `<|…|>`. It is empty while a multi-byte character is incomplete.
3. `{"type":"done", …}` with these fields:

| Field | Meaning |
|---|---|
| `stop_reason` | `stop`, `length`, `cancelled` or `context` |
| `output` | token ids |
| `text_tail` | text left in the UTF-8 buffer |
| `prompt_tokens` | prompt length |
| `reused_tokens` | prompt tokens taken from the session, not prefilled |
| `timings` | `queue_ms`, `vision_ms` (with images), `prefill_ms`, `generate_ms`, `prefill_tps`, `decode_tps` |
| `speculative` | `drafted`, `accepted` |
| `grammar_violations` | when the grammar was on |
| `run_id` | when the engine runs with `--runs DIR`; the record is at `DIR/<run_id>/run.json`, and the frames are in `frames.trace` next to it |

A job that fails instead ends with `error`. A job cancelled while queued gets `done` with `stop_reason: "cancelled"` and empty `output`.

**Cancellation** takes effect within one token: the engine checks before every pick, also inside speculative rounds. Measured: `done` 20 ms after `cancel`, with at most 2 tokens sent after it.

### `set_mode` (job)

`mode`: `"32k"` \| `"64k"` \| `"128k"`; optional `drafter` (bool). The engine is rebuilt in place, and the session (and prefix) is dropped. Reply: `result` with `mode`, `drafter`, `global_kv`, `load_s`.

### Prefix reuse (spec 5.8)

After a run, the session holds the prompt and every output token except the last. That is the token whose forward pass never ran.

When the next prompt starts with exactly those tokens, only the rest is prefilled, and `reused_tokens` says how many were taken over. The recipe for a chat client is:

```
next prompt = previous prompt + previous output + new turn tokens
```

The previous output includes its stop token. When the stop reason was not `stop`, the client also appends the tokens that close the model turn (`<|end_message|><|content_model_end_sampling|>`). The new turn's tokens are the difference between the template renderings with and without the new message. The template is append-only, so this works with placeholder assistant messages; `doli-cli chat` does exactly this.

- **Divergence:** a prompt that differs anywhere inside the held tokens, or is shorter than them, is prefilled in full. There is no arbitrary rewind: the short-convolution and sliding-window state cannot be rolled back further than the speculative window.
- **Images:** placeholders are compared by image content. The engine keys each image by a hash of its size and pixels, and a held image only matches the same image at the same position. Encodings of the last 8 images are cached, so a client that resends a conversation's images each turn pays the encoding once.
- **Replay:** runs that reused a prefix replay from a full prefill. The result is close, but not bit-exact, because chunk shapes differ. Use `reuse_prefix: false` for runs that must replay exactly. Runs with images cannot be replayed from their record.

### Images

- **Format:** raw RGB pixels. Decoding JPEG or PNG is the client's job (the Phase 2 server).
- **Size:** padded to a multiple of 40 px; each 40×40 px becomes one token, at most 4096 tokens per image (for example, 2560×2560 px). Larger images are rejected with `bad_request`; the client resizes them.
- **Encoding:** on the CPU, about 5.5 ms per token for small images (a 640×488 photo, 208 tokens, takes 1.2 s). It grows with the square of the token count for large ones.

### Tool-call grammar

A tool call is written as:

```
<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{…}}<|end_message|>
```

With the grammar on, the text after `<|content_invoke_tool_json|>` must stay a valid JSON prefix of `{"name":"<declared tool>","args":<object>}`, and only `<|end_message|>` may follow the closed object.

The sampler sees the top 32 candidates of each position. If none of them is allowed, it picks among them unconstrained and counts a violation (`grammar_violations`). Argument schemas are not checked here; `doli-server` validates arguments against the declared schema **[decision 2026-12-08]**.

## Aux role

`hello` adds `embedding_dim`.

| Job `type` | Fields | Reply (`result`) |
|---|---|---|
| `embed` | `texts`: array of strings | `embeddings` (one L2-normalised vector per text, JSON numbers **[decision 2026-12-08]**; a base64 field may be added later), `tokens` (count per text), `ms` |
| `rerank` | `query`, `documents`: array of strings | `scores` (p(yes) per document, 0–1), `tokens` (total), `ms` |

Qwen3-Embedding appends its end token itself; callers send plain text.

## Revision 2026-12-18 (Q6, additive): several models, chat module, structured events

The protocol stays at version 1: every change below is a new optional request field, a new reply field or a new event that a version 1 client does not ask for. Spec: `qwen4_spec.md` 9.1–9.2. The engine serves the model the file names (`general.architecture`: `inkling2_loop` for Inkling 2 Mini, `qwen4exp` for Qwen4 35B-A3B); the chat template, parser and tool-call grammar live in the engine (`engine/chat/`).

### Engine arguments

`doli-engine --role llm` accepts any supported model file. New: `--profile NAME` (the model profile name `hello.model.id` reports; default the architecture's: `inkling-2-mini`, `qwen4-35b-a3b`) and `--usage FILE` (expert-usage table, Qwen4; default `bench/calibration/qwen4-usage-doli.json`). `--drafter` defaults per model: Inkling's DSpark file on two cards; Qwen4's MTP sidecar `mtp-<model>-Q8_0.gguf` next to the model, on by default on both cards and on a card of sm_80 or newer alone, off on the Titan V alone and on the CPU (Q5 decision 1).

### `hello` (LLM role) adds

| Field | Meaning |
|---|---|
| `model` | `{"id", "architecture", "file", "quant"}`: the loaded model. `id` (`inkling-2-mini`, `qwen4-35b-a3b`, or the `--profile` name) is what clients show and key per-model settings on |
| `modes` | `[{"name", "max_ctx", "kv"}]`: the context modes this model offers in this configuration (`set_mode` accepts their names). Inkling: `32k`, `64k`, `128k`. Qwen4: `64k` (FP16 KV), `256k` (Q8), `1m` (NVFP4; not on the CPU) |
| `chat_format` | `"inkling2"` or `"qwen4"` |
| `turn_close` | token ids that close an assistant turn the output left open (a `length` or `cancelled` stop), so a client holding the conversation's tokens can append the next turn after them (Q7). Inkling `<\|end_message\|><\|content_model_end_sampling\|>`, Qwen4 `<\|im_end\|>` |
| `capabilities` | `{"vision", "drafter", "structured_output", "rewind", "parked_sessions", "tool_calls", "reasoning"}`; `reasoning` is `{"option": "reasoning_effort", "values": […], "default"}` |
| `layout` | model shape for the dashboards: `layers`, `visits`, `experts`, `experts_used`, `attention_layers`, then `loop` (Inkling) or `stages` (Qwen4's placement split) |
| `configuration`, `devices` | the hardware configuration (`dual`, `gpu0`, `gpu1`, `cpu`) and CUDA devices in pipeline order |
| `image` | with vision: `max_tokens`, `patch`, `merge`, `pixels_per_token` (side of the square one image token covers), `min_tokens` (Qwen4), `oversize` (`"resized"`: larger images are scaled down; `"rejected"`: `bad_request`) and `resize` (Q7; how a side becomes tokens: `"pad"` up to a multiple of `pixels_per_token`, Inkling; `"nearest"` to the nearest multiple, at least one, Qwen4) |

`status` adds `session_cache` (`snapshots`, `snapshot_bytes`, `parked`, `parked_bytes`) and, with a drafter, `drafter_stats` (`rounds`, `acceptance`, `best_length`, `pays`: false means the drafter costs more than it saves and should be off at the next start).

### `render` adds

- `reasoning_effort` takes the model's values (`capabilities.reasoning.values`): Inkling `none` … `max` or a number; Qwen4 `off`, `low`, `high`, `xhigh`. `enable_thinking` (bool) and `preserve_thinking` (bool, keep earlier turns' reasoning) are accepted for Qwen4.
- `render` takes `add_generation_prompt` (bool, default true; Q7). With false, Qwen4 leaves out the trailing `<|im_start|>assistant\n<think>`, so the rendering of a conversation is a prefix of the rendering of its continuation. Inkling's format has no generation prompt and ignores it.
- Reply field `prefix_ends`: token offsets where the stable part of the prompt ends (after the system prompt and the tool list). The engine keeps a snapshot there (Q5 decision 3), so a later prompt that diverges after that point resumes from it.
- Qwen4 renders an image part as `<|vision_start|><|image_pad|><|vision_end|>`, and adds the generation prompt `<|im_start|>assistant\n<think>` (plus `</think>` when reasoning is `off`), so the output starts in the reasoning channel.

### `generate` adds

| Field | Meaning |
|---|---|
| `events` | `"tokens"` (default: the version 1 `token` events) or `"structured"`: `delta` events from the engine's parser instead of `token` events |
| `stop` | default now the format's stop tokens (Inkling `[eos]`; Qwen4 `<\|im_end\|>`, `<\|endoftext\|>`) |
| `grammar` | the model's own tool-call syntax (below); `"tool_calls"` without `tools` allows any tool name |

**`delta` event** (structured events):

```json
{"type":"delta", "id":…, "channel":"reasoning"|"text", "text":"…"}
{"type":"delta", "id":…, "channel":"tool_call", "index":0, "name":"get_weather"}
{"type":"delta", "id":…, "channel":"tool_call", "index":0, "arguments_delta":"{\"city\":\"Paris\"}"}
```

Control tokens never appear in deltas. Leading and trailing whitespace of the reasoning and of each text segment is trimmed as the chat template does when it renders history. A tool call sends its `name` once the name is complete and its arguments as JSON when the call closes. The closing delta always comes and carries `valid` (Q7): `false` for a call that did not parse or names an undeclared tool (then without `arguments_delta`).

**`done`** adds, with structured events, `message`: `{"reasoning", "text", "tool_calls":[{"id", "name", "arguments", "valid", "raw" (when not valid)}]}`. A call to an undeclared tool or with malformed syntax has `valid: false` and keeps the raw text; an unterminated call at the end of the output is dropped. `done` also adds `token_channels` (Q7): one letter per output token, `c` control, `r` reasoning, `t` text, `k` tool call, for telemetry by content class. It also adds `reused_from`: `"resident"`, `"snapshot"` or `"parked"` when tokens were reused.

**Prefix reuse with rewind (Qwen4):** besides the held tokens, the engine keeps snapshots at `prefix_ends` and at the end of each run, and parks one session. A prompt that diverges inside the held tokens resumes from the latest snapshot at or before the divergence (`reused_from`), instead of a full prefill. Inkling's rule is unchanged.

**Tool-call syntax (Qwen4):** `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`. With the grammar on, NAME must be a declared tool, KEY one of its parameters, values of non-string parameters must be valid JSON, and only `</tool_call>` may follow `</function>`.

## Versioning

`protocol` in `hello` is 1. A client checks it on connect and refuses a higher major version. Revisions: 2026-12-18 (Q6, above).
