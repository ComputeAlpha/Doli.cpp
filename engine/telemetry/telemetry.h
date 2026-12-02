#pragma once

// Telemetry (spec 6): see frame.h (the per-token record) and recorder.h
// (trace files and the shared-memory ring). Capture on the GPU is part of the
// CUDA session; replay (Tier C) is doli-replay.

#include "telemetry/frame.h"
#include "telemetry/recorder.h"
