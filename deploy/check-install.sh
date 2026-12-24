#!/usr/bin/env bash
# Checks deploy/install.md on a clean Ubuntu 24.04: runs its command blocks in
# order, as a normal user with sudo, in a fresh ubuntu:24.04 container with
# both GPUs (CDI) and the host's ~/models (read-only). Then it asks the
# installed server for the web app, one chat turn and one agent request over
# /v1/chat/completions on the real engines, under Inkling 2 Mini (the
# example configuration's model) and then, when ~/models has it, Qwen4.
#
#   deploy/check-install.sh [OUT_DIR]     default: a new directory in $TMPDIR
#
# The working tree, uncommitted changes included, stands in for the clone in
# step 5. Blocks are marked in install.md with an HTML comment just above:
#   verify: skip ...        not run (driver, systemd, downloads the mount covers)
#   verify: hidden ...      run, though only meant for the check
#   verify: background ...  run in the background (the server)
#   verify: wait-health     run once /api/health says "ok"
# Takes 30-60 minutes, most of it CUDA's download (cached for the next run in
# ~/.cache/doli-install-check/apt) and the build. Needs about
# 10 GB free on each GPU while the engines load, and 40 GB of RAM for Qwen4.
set -euo pipefail

if [[ "${1:-}" == "--inside" ]]; then
  # --- In the container, as root: a user like the guide's reader ----------------------
  export DEBIAN_FRONTEND=noninteractive
  # Keep downloaded packages (in the mounted cache): the image deletes them by default.
  rm -f /etc/apt/apt.conf.d/docker-clean
  echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' >/etc/apt/apt.conf.d/keep-cache
  apt-get update -qq
  apt-get install -y -qq sudo python3 procps >/dev/null
  useradd -m -s /bin/bash doli
  echo "doli ALL=(ALL) NOPASSWD:ALL" >/etc/sudoers.d/doli
  ln -s /models /home/doli/models
  mkdir /home/doli/Doli.cpp
  tar -xf /out/src.tar -C /home/doli/Doli.cpp
  chown -R doli:doli /home/doli/Doli.cpp
  python3 - /home/doli/Doli.cpp/deploy/install.md /out/steps.sh <<'PY'
import re, sys
md, out = open(sys.argv[1]).read(), open(sys.argv[2], "w")
WAIT_GPU = """# The check's own addition: on a shared machine, wait until both GPUs have room for the engines.
for i in $(seq 2160); do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -n | head -1)
  [ "${free:-0}" -ge 10500 ] && break
  [ $((i % 60)) -eq 1 ] && echo "waiting for free GPU memory (least free: ${free} MiB)"
  sleep 20
done
"""
out.write("set -euxo pipefail\nexport PATH=/usr/local/cuda-12.8/bin:$PATH\n")
mark = None
for m in re.finditer(r"<!-- verify: ([a-z-]+)[^>]*-->\s*\n|```bash\n(.*?)```", md, re.S):
    if m.group(1):
        mark = m.group(1)
        continue
    body = m.group(2)
    if mark == "skip":
        pass
    elif mark == "background":
        out.write(WAIT_GPU)
        out.write(f"( {body.strip()} ) >/out/server.log 2>&1 &\necho $! >/out/server.pid\n")
    elif mark == "wait-health":
        out.write('for i in $(seq 600); do curl -sf http://127.0.0.1:8420/api/health | grep -q \'"status": *"ok"\' && break; sleep 1; done\n')
        out.write(body)
    else:
        out.write(body)
    mark = None
PY
  cat >>/out/steps.sh <<'SH'
# --- After the guide: the app, one chat turn and an agent request, per model -------------
curl -sf http://127.0.0.1:8420/ | grep -q '<title>Doli.cpp</title>'
turns() {  # turns MODEL_ID: the served model answers a chat turn and two /v1 rounds (one agent session)
  local model="$1"
  curl -sf http://127.0.0.1:8420/api/health | python3 -c 'import json,sys; h=json.load(sys.stdin); assert h["status"]=="ok", h'
  curl -sf http://127.0.0.1:8420/api/system | python3 -c "import json,sys; m=json.load(sys.stdin)['model']; assert m['id']=='$model', m['id']; assert m['vscode_entry']['url'].endswith('/v1/chat/completions')"
  chat=$(curl -sf -X POST -H 'content-type: application/json' -d '{}' http://127.0.0.1:8420/api/chats | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
  curl -sfN -X POST -H 'content-type: application/json' -d '{"content": "What is 2+2? Just the number."}' \
    "http://127.0.0.1:8420/api/chats/$chat/messages" >"/out/turn-$model.sse"
  grep -q '^event: done' "/out/turn-$model.sse"
  curl -sf http://127.0.0.1:8420/v1/models | grep -q "\"$model\""
  curl -sfN -X POST -H 'content-type: application/json' \
    -d '{"model": "x", "stream": true, "max_completion_tokens": 64, "messages": [{"role": "user", "content": "Say hello."}]}' \
    http://127.0.0.1:8420/v1/chat/completions >"/out/v1-$model.sse"
  grep -q '^data: \[DONE\]' "/out/v1-$model.sse"
  python3 - "$model" <<'PY'
import json, sys, urllib.request
base = "http://127.0.0.1:8420"
def post(body):
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))
msgs = [{"role": "user", "content": "Name a prime number. Just the number."}]
a = post({"model": "x", "max_completion_tokens": 64, "reasoning_effort": "low", "messages": msgs})["choices"][0]["message"]
msgs += [{"role": "assistant", "content": a["content"]}, {"role": "user", "content": "And another one?"}]
b = post({"model": "x", "max_completion_tokens": 64, "reasoning_effort": "low", "messages": msgs})
runs = json.load(urllib.request.urlopen(base + "/api/runs?source=api&limit=2"))["runs"]
assert runs[0]["model_id"] == sys.argv[1], runs[0]
assert runs[0]["session_of"] == runs[1]["id"] and runs[0]["round"] == 2, runs  # one agent session
assert b["usage"]["prompt_tokens_details"]["cached_tokens"] > 0, b["usage"]  # the second round reused the first
print(f"{sys.argv[1]}: agent session ok, round 2 reused {b['usage']['prompt_tokens_details']['cached_tokens']} tokens")
PY
}
turns inkling-2-mini
# The guide's server runs in a subshell: stop it by name (the container's own processes only).
pkill -TERM -f /opt/doli/bin/doli-server || true
for i in $(seq 60); do pgrep -f /opt/doli/bin/doli- >/dev/null || break; sleep 1; done
if [ -f ~/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf ]; then
  # The same under Qwen4 (install.md step 11, "Choosing the model").
  /opt/doli/bin/doli-server --config /etc/doli/server.json --model qwen4-35b-a3b >/out/server-qwen4.log 2>&1 &
  echo $! >/out/server.pid
  for i in $(seq 900); do curl -sf http://127.0.0.1:8420/api/health | grep -q '"status": *"ok"' && break; sleep 1; done
  turns qwen4-35b-a3b
  pkill -TERM -f /opt/doli/bin/doli-server || true
else
  echo "no Qwen4 model under ~/models: Qwen4 not checked"
fi
echo "INSTALL CHECK PASSED"
SH
  chmod 755 /out/steps.sh
  cd /home/doli
  sudo -u doli -H bash -lc 'cd ~ && bash /out/steps.sh' 2>&1 | tee /out/steps.log
  exit "${PIPESTATUS[0]}"
fi

# --- On the host --------------------------------------------------------------------------
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$(mktemp -d "${TMPDIR:-/tmp}/doli-install-check-XXXXXX")}"
mkdir -p "$OUT" && chmod 777 "$OUT"  # the container user writes its logs here
OUT="$(cd "$OUT" && pwd)"
( cd "$ROOT" && { git ls-files -co --exclude-standard; find .git -type f; } | tar -cf "$OUT/src.tar" -T - )
cp "$0" "$OUT/check-install.sh"
# Downloaded .deb files survive between checks (CUDA alone is about 3 GB).
APT_CACHE="${DOLI_CHECK_APT_CACHE:-$HOME/.cache/doli-install-check/apt}"
mkdir -p "$APT_CACHE"
echo "install check: logs in $OUT"
docker run --rm --platform linux/amd64 --name "doli-install-check-$$" \
  --device nvidia.com/gpu=all --shm-size 2g --ulimit memlock=-1:-1 \
  -v "$HOME/models:/models:ro" -v "$OUT:/out" -v "$APT_CACHE:/var/cache/apt/archives" \
  ubuntu:24.04 bash /out/check-install.sh --inside
