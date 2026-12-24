#pragma once
// Run analytics from trace files (spec 6.2, 6.3; wire format:
// docs/contracts/telemetry.md).
//
// After a run ends the server indexes its trace (frame count, where the
// frames start) and computes the per-run aggregates stored in
// run_aggregates. The /api/analytics endpoints merge those aggregates
// across runs; co-activation is computed on demand from the traces, for one
// layer visit at a time.
//
// Frames cover generated tokens. Frame k ran output token k, and its
// routing produced output token k+1, so it is classed by token k+1 (the
// token being written: reasoning, answer or tool call).

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "chat/structured.h"
#include "common/json.h"
#include "telemetry/frame.h"

namespace doli::server::analytics {

namespace tel = doli::telemetry;

inline constexpr int kExperts = 128;       // routed experts per layer (Inkling 2 Mini, frame version 1)
inline constexpr int kExpertsQwen4 = 256;  // Qwen4-35B-A3B (frame version 2)
inline constexpr int kFrameSize = static_cast<int>(sizeof(tel::TokenFrame));

class TraceError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct TraceIndex {
  std::filesystem::path path;
  std::int64_t frames_offset = 0;  // byte offset of frame 0
  std::int64_t frame_count = 0;    // whole frames in the file now
  json::Value meta;                // the trace's metadata JSON
};

// Reads the header; the frame count is taken from the file size (a partial
// last frame is ignored). Throws TraceError.
TraceIndex index_trace(const std::filesystem::path& path);

// Frames [start, start + count) as raw bytes, clipped to the file.
std::string read_frame_bytes(const TraceIndex& idx, std::int64_t start, std::int64_t count);

// All frames of a trace.
std::vector<tel::TokenFrame> read_frames(const std::filesystem::path& path);

// The three run_aggregates columns.
struct RunAggregates {
  json::Value expert_hist;           // {"visits", "experts", "classes": {name: [visits * experts counts]}}
  // Version 1 (Inkling): loop deltas, pass-to-pass routing overlap, entropy,
  // residual norms. Version 2 (Qwen4, no loop): entropy, residual norms,
  // tier hits and QSA statistics. `frame_version` says which.
  json::Value loop_stats;
  json::Value throughput_breakdown;  // per-token time by stage, hop, rounds, speculative, spill
};

// `classes` are the output tokens' classes (StructuredOutput::classes());
// may be empty, then every frame counts as answer. The layout follows the
// frames' version.
RunAggregates aggregate_run(const std::vector<tel::TokenFrame>& frames,
                            const std::vector<TokenClass>& classes);

// Merges per-run aggregates (one row per run) into one: histograms are
// summed, means are weighted by their sample counts.
json::Value merge_expert_hist(const std::vector<json::Value>& rows);
json::Value merge_loop_stats(const std::vector<json::Value>& rows);
json::Value merge_throughput(const std::vector<json::Value>& rows);

// Co-activation for one layer visit over the given traces: how often each
// pair of experts was routed together. Returns {"visit", "frames",
// "experts": [count per expert], "pairs": [[a, b, count], ...]} with the
// `top` most frequent pairs.
json::Value coactivation(const std::vector<std::filesystem::path>& traces, int visit, int top);

// Layer and pass of an Inkling visit (0..47): layers 0-5, 6-17 three times,
// 18-23. (Qwen4: a visit is its layer, pass 0.)
void visit_layer(int visit, int& layer, int& pass) noexcept;

}  // namespace doli::server::analytics
