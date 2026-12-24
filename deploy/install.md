# Installing Doli.cpp on Ubuntu 24.04

This guide takes a clean Ubuntu 24.04 machine to a running Doli.cpp at
http://127.0.0.1:8420. You build from source and install under `/opt/doli`.
`doli-server` runs as your own user under systemd and starts both engines
itself.

**Checked (U0, 2026-12-24).** Every command block below was run in order by
`deploy/check-install.sh`, in a fresh `ubuntu:24.04` container with both GPUs
passed through and `~/models` mounted. The run built and installed everything.
It then answered a chat turn, a streamed `/v1` request and a two-round agent
session on the GPUs, first under Inkling 2 Mini and then under Qwen4 35B-A3B. A few blocks don't apply in a container;
each is marked with a `verify:` comment that says so.

**Assumed below:**
- You run the commands as a normal user with `sudo`.
- The source goes in `~/Doli.cpp`.
- Models go in `~/models`.

## What you need

| | |
|---|---|
| OS | Ubuntu 24.04 LTS, x86-64 |
| CPU | AVX-512 (the build targets Zen 4/5: `-march=znver4`) |
| GPUs | An RTX 3080 Ti (sm_86) and a Titan V (sm_70), as in spec 3. Either card alone also works, more slowly |
| RAM | 32 GB for Inkling 2 Mini; 64 GB for Qwen4 35B-A3B, whose experts that do not fit in VRAM, and its `1m` cache, live in RAM |
| Driver | NVIDIA 580 branch. It is the last one that supports Volta, so hold it there |
| Disk | Models: about 20 GB for Inkling 2 Mini, 38 GB for Qwen4 (70 GB free while its download is merged). Then 10 GB for CUDA, 5 GB for the build |
| Network | Only for the install: apt, NVIDIA's and NodeSource's repositories, GitHub, Hugging Face |

`deploy/toolchain.md` has the exact versions this was built and tested with.

## 1. NVIDIA driver

<!-- verify: skip (a container uses the host's driver) -->
```bash
sudo apt-get update
sudo apt-get install -y nvidia-driver-580
sudo apt-mark hold nvidia-driver-580
sudo reboot
```

After the reboot, `nvidia-smi` should list both cards.

## 2. Packages

```bash
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
  build-essential g++-13 cmake ninja-build git curl ca-certificates gnupg python3 \
  libgtest-dev libspdlog-dev libfmt-dev \
  libpq-dev libjpeg-turbo8-dev libpng-dev nlohmann-json3-dev libcmark-gfm-dev \
  uuid-dev zlib1g-dev libssl-dev libjsoncpp-dev libcurl4-openssl-dev libbrotli-dev \
  postgresql-16 postgresql-16-pgvector
```

## 3. CUDA 12.8

From NVIDIA's repository. The build refuses any other toolkit.

```bash
curl -fsSLo /tmp/cuda-keyring.deb \
  https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i /tmp/cuda-keyring.deb
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y cuda-toolkit-12-8
sudo apt-mark hold cuda-toolkit-12-8
```

## 4. Node.js 22

Node.js is needed only to build the web app. Ubuntu's own `nodejs` (18) is too old for Vite.

```bash
curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key \
  | sudo gpg --dearmor --yes -o /usr/share/keyrings/nodesource.gpg
echo "deb [signed-by=/usr/share/keyrings/nodesource.gpg] https://deb.nodesource.com/node_22.x nodistro main" \
  | sudo tee /etc/apt/sources.list.d/nodesource.list
sudo apt-get update
sudo apt-get install -y nodejs
node --version   # v22.x
```

## 5. The source

<!-- verify: skip (the check copies the working tree in instead) -->
```bash
git clone https://github.com/ComputeAlpha/Doli.cpp.git ~/Doli.cpp
```

## 6. Drogon

`doli-server` needs Drogon 1.9. Ubuntu ships 1.8.7, which cannot stream SSE
without blocking a thread. The script builds 1.9.14 into
`~/.local/opt/doli-deps`. Run it as yourself, not with sudo.

```bash
cd ~/Doli.cpp
deploy/build-drogon.sh
```

## 7. Build

Build the web app first, so the install below includes it.

```bash
cd ~/Doli.cpp/web
npm ci
npm run build
cd ~/Doli.cpp
cmake --preset release
cmake --build --preset release
ctest --preset unit
```

`ctest --preset unit` needs no GPU, models or database. It should end with
`100% tests passed`.

## 8. Install

```bash
cd ~/Doli.cpp
sudo cmake --install build/release --prefix /opt/doli
```

This installs:
- `/opt/doli/bin`: `doli-server`, `doli-engine` and the tools.
- `/opt/doli/share/doli/web`: the web app.
- `/opt/doli/share/doli/deploy`: the systemd unit and an example configuration.
- `/opt/doli/share/doc/doli`: the specification and API contracts.

The installed `doli-server` finds `doli-engine` and the web app next to
itself, so neither needs configuring.

## 9. PostgreSQL

`doli-server` connects over the local socket with peer authentication, as
your user, so no password is stored anywhere. `deploy/postgres.md` explains
each step, and how to get pgvector 0.8 or later (recommended).

<!-- verify: skip (Ubuntu starts the cluster at install; a container has no init) -->
```bash
sudo systemctl enable --now postgresql
```

<!-- verify: hidden (the container starts the cluster by hand) -->
```bash
sudo pg_ctlcluster 16 main start
```

```bash
sudo -u postgres createuser --createdb --createrole "$USER"
sudo -u postgres createdb -O "$USER" doli
sudo -u postgres psql -d template1 -c 'CREATE EXTENSION IF NOT EXISTS vector'
sudo -u postgres psql -d doli -c 'CREATE EXTENSION IF NOT EXISTS vector'
/opt/doli/bin/doli-server --migrate-only
```

## 10. Models

Doli serves one model at a time. Pick one, or fetch both and choose in step 11:

| | Inkling 2 Mini (`inkling`) | Qwen4 35B-A3B (`qwen4`) |
|---|---|---|
| Download | about 18 GB | about 36 GB, in 3 parts merged into one file |
| Context modes | 32k, 64k, 128k | 64k, 256k, 1m |
| Fits | in VRAM on both cards | in VRAM plus RAM (64 GB) |
| Good for | quick chats | long documents and coding agents (VS Code) |

`deploy/fetch-models.sh` fetches only what you name, into `~/models`, and
keeps files that are already there. The retrieval models (embedder and
reranker, 1.3 GB) come with either. `deploy/models.md` explains each file.

<!-- verify: skip (the check mounts the host's ~/models) -->
```bash
sudo apt-get install -y pipx && pipx install huggingface_hub[cli] && pipx ensurepath
export PATH="$HOME/.local/bin:$PATH"
cd ~/Doli.cpp
deploy/fetch-models.sh inkling        # or: qwen4, or: all
```

Check the machine and the files:

```bash
/opt/doli/bin/doli-info
~/Doli.cpp/deploy/fetch-models.sh --check inkling   # the same names as above
/opt/doli/bin/doli-inventory ~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf | sed -n 1,5p
```

`doli-info` exits 0 when the CPU baseline is met and both GPUs run their own code.
`fetch-models.sh --check` exits 1 and lists what is missing.

## 11. Configuration

```bash
sudo mkdir -p /etc/doli
sudo cp /opt/doli/share/doli/deploy/doli-server.example.json /etc/doli/server.json
```

The defaults work as they are:
- port 8420 on 127.0.0.1 only;
- the `doli` database;
- both engines;
- the engine from `/opt/doli/bin`;
- run records (frames for playback and replay, about 2 KB per generated token) kept for 7 days in `~/.local/state/doli/runs`. Set `"run_retention_days"` to keep them longer, or 0 to keep them forever. The System screen shows how much they take.

The keys are described in `docs/contracts/frontend.md` and
`server/config/config.h`. Model and context settings are made in the app,
under **Settings**.

**Choosing the model.** `"model"` in `/etc/doli/server.json` names the one
the server runs: `inkling-2-mini` (the example's) or `qwen4-35b-a3b`.
Changing it takes a restart. Chats, runs and settings are kept per model, so
you can switch back and forth. To serve Qwen4:

<!-- verify: skip (the check serves Qwen4 with --model after the guide) -->
```bash
sudo sed -i 's/"model": *"[^"]*"/"model": "qwen4-35b-a3b"/' /etc/doli/server.json
```

`doli-server --model qwen4-35b-a3b` does the same for one run.

## 12. Start

First start the server once in the foreground. It shows the engines loading
and catches mistakes early. The LLM role takes about a minute to load.

<!-- verify: background (the check starts it, waits for health, then stops it) -->
```bash
/opt/doli/bin/doli-server --config /etc/doli/server.json
```

When the log shows `http: listening on 127.0.0.1:8420`, check it from another terminal:

<!-- verify: wait-health -->
```bash
curl -s http://127.0.0.1:8420/api/health
```

The answer says `"status": "ok"` once both engines are ready. Stop the
foreground server with Ctrl+C, then run it as a service:

<!-- verify: skip (no systemd in a container) -->
```bash
sudo cp /opt/doli/share/doli/deploy/doli-server@.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now "doli-server@$USER"
journalctl -u "doli-server@$USER" -f
```

Open **http://127.0.0.1:8420**. The server listens only on the loopback
address. To use it from another machine, forward the port over SSH:
`ssh -L 8420:127.0.0.1:8420 <host>`.

### Choosing the model

The server serves one model at a time, named by the config file's `model`
key: `inkling-2-mini` (the default) or `qwen4-35b-a3b` (Qwen4 35B-A3B; its
files are listed in `deploy/models.md`). To switch, change the key and
restart the service. Chats carry over: a chat started under one model
continues under the other, with a full prefill on its first turn. Settings
such as the context mode, sampler and reasoning effort are kept per model.
File paths and extra engine arguments can be set per model:

```json
{
  "model": "qwen4-35b-a3b",
  "profiles": {"qwen4-35b-a3b": {"model": "/srv/models/Qwen4-35B-A3B-Q4_K_M.gguf", "default_mode": "256k"}}
}
```

`doli-server --model qwen4-35b-a3b` overrides the key for one run. The
systemd unit's instance name is the Unix user the server runs as, not the
model.

### Using Doli from VS Code

The server also speaks OpenAI's Chat Completions format at
`http://127.0.0.1:8420/v1` (`docs/contracts/openai.md`), so VS Code's agent
and other coding agents can use the served model. On the System page, open
**VS Code entry** under Model and copy it. In VS Code, run **Chat: Manage
Language Models**, choose **Add Models** → **Custom Endpoint**, give the
group a name (say `Doli`), any API key (none is checked) and the API type
**Chat Completions**. VS Code then opens `chatLanguageModels.json`: put the
copied entry in that group's `"models"` list, save, and pick the model in
the chat's model picker (restart VS Code if it does not show).

Agent requests run in the model's agent context mode (Settings → Agents:
Qwen4 `1m`, Inkling `128k`). The first agent request switches the engine
up to it, which takes 5–15 s once. Requests from VS Code and Doli's chats
share the one engine and wait for each other.

## Upgrading

<!-- verify: skip (needs the service) -->
```bash
cd ~/Doli.cpp && git pull
(cd web && npm ci && npm run build)
cmake --build --preset release && ctest --preset unit
sudo cmake --install build/release --prefix /opt/doli
sudo systemctl restart "doli-server@$USER"
```

Migrations run at start-up. The web app is read at start-up, so a new build
needs the restart.

A release that adds or changes model files says so; `deploy/fetch-models.sh
--check MODEL` tells you whether yours are complete, and running it without
`--check` fetches only what is missing.

## Uninstalling

<!-- verify: skip -->
```bash
sudo systemctl disable --now "doli-server@$USER"
sudo rm -rf /opt/doli /etc/doli /etc/systemd/system/doli-server@.service
# Data, if you want it gone too:
#   sudo -u postgres dropdb doli
#   rm -rf ~/.local/state/doli    (run records)
#   rm -rf ~/.local/opt/doli-deps (Drogon)
```

## When something is wrong

| Symptom | Cause |
|---|---|
| The page says "The Doli.cpp web app is not installed" | `web/dist` was not built before `cmake --install`. Run step 7's web part, install again and restart |
| `/api/health` says `degraded` and the database is not ok | PostgreSQL is down, or your user has no role. See step 9 |
| An engine shows `failed` on the System screen | Read `journalctl -u doli-server@$USER`. A missing model file or another process holding GPU memory are the usual causes. **Restart** on the System screen tries again |
| CMake: "CUDA 12.8 required" | Another toolkit was found first. The presets point at `/usr/local/cuda-12.8` |
| CMake warns that Drogon was not found | Step 6 was skipped, or it ran under sudo (the build then went to `/root`) |
