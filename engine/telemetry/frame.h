#pragma once

// Telemetry token frame (spec 6.1, 6.2): one fixed-size binary record per
// generated token. The layout is the wire format of trace files and of the
// shared-memory ring (docs/contracts/telemetry.md); fields are little-endian
// and the struct has no padding.
//
// Tier A (every token): routing of all 48 layer visits (expert ids, gate
// weights, router entropy), GPU time per stage, hand-off time, tier hits and
// speculative-decoding counters.
// Tier B (every Nth token, flag kTierB): residual norm per visit, change
// between loop passes per core layer, attention entropy per head of the
// global-attention visits, KV occupancy.

#include <cstdint>
#include <cstring>

namespace doli::telemetry {

inline constexpr std::uint32_t kFrameMagic = 0x464C4F44;  // "DOLF"
inline constexpr std::uint16_t kFrameVersion = 1;

// Inkling 2 Mini dimensions the frame is laid out for.
inline constexpr int kVisits = 48;       // layer evaluations per token
inline constexpr int kExpertsUsed = 8;   // routed experts per evaluation
inline constexpr int kCoreLayers = 12;   // looped layers
inline constexpr int kLoopDeltas = 2;    // pass 1 -> 2, pass 2 -> 3
inline constexpr int kGlobalVisits = 8;  // global-attention evaluations
inline constexpr int kHeads = 24;

enum FrameFlags : std::uint16_t {
  kTierB = 1u << 0,        // Tier B fields are valid
  kSpeculative = 1u << 1,  // the token came out of a draft-and-verify round
};

// Stage timings (GPU time from global-timer stamps; kSample is host time).
enum StageIndex { kPrefix, kPass1, kPass2, kPass3, kSuffix, kHead, kSample, kNumStages };

struct TokenFrame {
  std::uint32_t magic;
  std::uint16_t version;
  std::uint16_t flags;
  std::int64_t pos;              // position of the token this row ran
  std::int32_t token;            // the token run at pos
  std::int32_t next;             // the token picked from this row's output
  std::uint8_t mtp_len;          // draft length of the round (0: plain step)
  std::uint8_t mtp_accepted;     // drafts accepted in the round
  std::uint8_t mtp_row;          // row of this token within the round
  std::uint8_t t2_layers;        // layers whose experts were read from host memory
  std::uint16_t kv_host_blocks;  // global KV blocks in host memory
  std::uint16_t reserved0;
  float stage_ms[kNumStages];
  float hop_ms[2];  // edge -> core, core -> edge (0 on one device)
  float round_ms;   // host wall time of the forward pass (or round) this row was part of
  std::uint8_t expert[kVisits][kExpertsUsed];
  std::uint16_t gate[kVisits][kExpertsUsed];  // FP16 routing weights
  std::uint16_t router_entropy[kVisits];      // FP16, nats
  // Tier B.
  float resid_norm[kVisits];                          // L2 norm of the residual after each visit
  float loop_delta[kLoopDeltas][kCoreLayers];         // L2 norm of the change between passes
  std::uint16_t attn_entropy[kGlobalVisits][kHeads];  // FP16, nats (sink included)
  std::int64_t kv_rows;                               // positions in the caches after this row
};

static_assert(sizeof(TokenFrame) == 2000, "frame layout changed: bump kFrameVersion");

// IEEE half (the FP16 fields) to float, on the host.
inline float half_to_float(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  std::uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {  // subnormal: normalise
      exp = 127 - 15 + 1;
      while (!(man & 0x400u)) {
        man <<= 1;
        --exp;
      }
      bits = sign | (exp << 23) | ((man & 0x3FFu) << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (man << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

}  // namespace doli::telemetry
