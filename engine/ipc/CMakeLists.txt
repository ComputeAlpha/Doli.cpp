# Unix-socket protocol between doli-server and doli-engine: requests, token streams, cancellation.
# Planned module (docs/doli_plan.md); interface-only until it has sources.

doli_add_module(ipc
  DEPS
    doli::common
)
