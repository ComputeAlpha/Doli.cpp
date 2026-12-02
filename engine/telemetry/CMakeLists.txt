# Telemetry (spec 6): the token frame, trace files and the shared-memory ring.
# GPU capture lives in the CUDA session (graph/inkling2_loop/cuda_session.cpp).

doli_add_module(telemetry
  SOURCES recorder.cpp
  DEPS doli::common
  PRIVATE_DEPS rt
)
