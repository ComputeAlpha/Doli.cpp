# Unix-socket protocol between doli-server and doli-engine: framing, sockets,
# connection threads. Contract: docs/contracts/ipc.md.

doli_add_module(ipc
  SOURCES
    ipc.cpp
  DEPS
    doli::common
    Threads::Threads
)
