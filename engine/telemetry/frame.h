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
//
// That is version 1 (TokenFrame, Inkling 2 Mini). Version 2 (TokenFrameV2,
// Qwen4, below) has the same size and header; readers select the layout by
// the frame's `version`.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace doli::telemetry {

inline constexpr std::uint32_t kFrameMagic = 0x464C4F44;  // "DOLF"
inline constexpr std::uint16_t kFrameVersion = 1;    // Inkling 2 Mini (TokenFrame)
inline constexpr std::uint16_t kFrameVersion2 = 2;   // Qwen4 (TokenFrameV2)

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
  std::uint16_t reserved0;       // 0 in version 1; the model tag in version 2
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

// ---------------------------------------------------------------------------
// Version 2 (Qwen4 spec 12): same size and header; the body is laid out for
// Qwen4-35B-A3B (40 layer visits, no loop, 10 QSA layers of 16 heads).
// Sessions, the ring and trace files carry it as a TokenFrame (the same
// 2,000 bytes); readers select the layout by the frame's `version` and use
// as_v2() / from_v2() to view it. The header (bytes 0-71) has the same
// fields at the same offsets as version 1, apart from the model tag in what
// version 1 reserves, so the generator fills either version alike.
// ---------------------------------------------------------------------------

inline constexpr int kQwen4Visits = 40;  // layers, one visit each
inline constexpr int kQsaLayers = 10;    // QSA (sparse attention) layers 3, 7, ..., 39
inline constexpr int kQsaHeads = 16;
inline constexpr int kQsaDistBins = 4;   // selected blocks within 4K, 32K, 256K positions, beyond

// Model tags (TokenFrameV2::model).
enum ModelTag : std::uint16_t { kModelUnknown = 0, kModelQwen4_35B_A3B = 1 };

// Version 2 meanings of stage_ms (index kSample = 6 is unchanged).
enum StageIndexV2 {
  kStage1 = 0,     // first pipeline stage's layers (the Titan V on both cards; the card alone on one)
  kStage2 = 1,     // second stage's layers (the 3080 Ti on both cards; 0 on one card)
  kHeadV2 = 2,     // final mixer, LM head and top-k on the last stage
  kCpuExperts = 3, // host time of the CPU (T3) expert calls of the pass
  kMtpDraft = 4,   // host wall time of the MTP drafts proposed for this round (0: none)
  kReserved5 = 5,
};
static_assert(kSample == 6 && kNumStages == 7);

struct TokenFrameV2 {
  // Header: as TokenFrame.
  std::uint32_t magic;
  std::uint16_t version;  // kFrameVersion2
  std::uint16_t flags;
  std::int64_t pos;
  std::int32_t token;
  std::int32_t next;
  std::uint8_t mtp_len;
  std::uint8_t mtp_accepted;
  std::uint8_t mtp_row;
  std::uint8_t t2_layers;        // layers whose cold experts the GPU reads from host memory (T2)
  std::uint16_t kv_host_blocks;  // K/V row blocks (256 positions) in host memory, all QSA layers
  std::uint16_t model;           // ModelTag
  float stage_ms[kNumStages];    // StageIndexV2
  float hop_ms[2];               // [0] stage 1 -> stage 2 hand-off (0 on one card); [1] 0
  float round_ms;
  // Tier A.
  std::uint8_t expert[kQwen4Visits][kExpertsUsed];   // routed experts, in routing order
  std::uint16_t gate[kQwen4Visits][kExpertsUsed];    // FP16 routing weights (renormalised top-8)
  std::uint16_t router_entropy[kQwen4Visits];        // FP16, nats, of the softmax over all experts
  std::uint8_t cold[kQwen4Visits];                   // experts of the top-8 not resident in VRAM
  std::uint32_t qsa_host_rows[kQsaLayers];           // selected K/V rows read from host RAM (`1m`)
  // Tier B.
  float resid_norm[kQwen4Visits];                    // L2 norm of the whole hyper-connection residual
  std::uint16_t attn_entropy[kQsaLayers][kQsaHeads]; // FP16, nats, over the attended rows
  std::uint16_t qsa_select[kQsaLayers][kQsaDistBins];// FP16 share of the selected indexer blocks
  std::int64_t kv_rows_vram;                         // K/V positions in VRAM, summed over QSA layers
  std::int64_t kv_rows_host;                         // ... in host RAM
  std::uint8_t reserved[224];
  std::int64_t kv_rows;                              // positions in the caches after this row
};

static_assert(sizeof(TokenFrameV2) == sizeof(TokenFrame), "versions share the frame size");
static_assert(offsetof(TokenFrameV2, pos) == 8 && offsetof(TokenFrameV2, next) == 20 &&
              offsetof(TokenFrameV2, mtp_len) == 24 && offsetof(TokenFrameV2, kv_host_blocks) == 28 &&
              offsetof(TokenFrameV2, model) == 30 && offsetof(TokenFrameV2, stage_ms) == 32 &&
              offsetof(TokenFrameV2, hop_ms) == 60 && offsetof(TokenFrameV2, round_ms) == 68);
static_assert(offsetof(TokenFrameV2, expert) == 72 && offsetof(TokenFrameV2, gate) == 392 &&
              offsetof(TokenFrameV2, router_entropy) == 1032 && offsetof(TokenFrameV2, cold) == 1112 &&
              offsetof(TokenFrameV2, qsa_host_rows) == 1152 && offsetof(TokenFrameV2, resid_norm) == 1192 &&
              offsetof(TokenFrameV2, attn_entropy) == 1352 && offsetof(TokenFrameV2, qsa_select) == 1672 &&
              offsetof(TokenFrameV2, kv_rows_vram) == 1752 && offsetof(TokenFrameV2, kv_rows_host) == 1760 &&
              offsetof(TokenFrameV2, reserved) == 1768 && offsetof(TokenFrameV2, kv_rows) == 1992,
              "frame version 2 layout (docs/contracts/telemetry.md)");
static_assert(offsetof(TokenFrame, kv_rows) == offsetof(TokenFrameV2, kv_rows));

// Views between the two layouts (the same bytes).
inline TokenFrameV2 as_v2(const TokenFrame& f) noexcept { return std::bit_cast<TokenFrameV2>(f); }
inline TokenFrame from_v2(const TokenFrameV2& f) noexcept { return std::bit_cast<TokenFrame>(f); }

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
