#pragma once

// Telemetry export (spec 6.1, 6.2): append-only trace files and a
// shared-memory ring for live consumers (the Phase 2 server). Wire formats are
// in docs/contracts/telemetry.md.
//
// Trace file: TraceHeader, then meta_len bytes of run metadata (JSON), then
// TokenFrame records until the end of the file.
//
// Shared-memory ring (POSIX shm, one producer): RingHeader, then `capacity`
// slots of {seq, TokenFrame}. The producer never waits: when the consumer
// falls behind, old frames are overwritten. Frame i goes to slot
// i % capacity; its seq is set to i + 1 after the frame is written (and to 0
// while it is being written), so a reader detects overwritten or torn slots.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "telemetry/frame.h"

namespace doli::telemetry {

struct TraceHeader {
  char magic[8];  // "DOLITRC\0"
  std::uint32_t version;
  std::uint32_t frame_size;
  std::uint32_t meta_len;
  std::uint32_t reserved;
};
static_assert(sizeof(TraceHeader) == 24);

class TraceWriter {
 public:
  TraceWriter() = default;
  TraceWriter(const std::filesystem::path& path, std::string_view meta_json);
  ~TraceWriter();
  TraceWriter(TraceWriter&& o) noexcept;
  TraceWriter& operator=(TraceWriter&& o) noexcept;
  TraceWriter(const TraceWriter&) = delete;
  TraceWriter& operator=(const TraceWriter&) = delete;

  bool is_open() const noexcept { return f_ != nullptr; }
  void write(std::span<const TokenFrame> frames);
  void flush();
  void close();
  std::uint64_t frames_written() const noexcept { return n_; }

 private:
  std::FILE* f_ = nullptr;
  std::uint64_t n_ = 0;
};

class TraceReader {
 public:
  explicit TraceReader(const std::filesystem::path& path);
  ~TraceReader();
  TraceReader(const TraceReader&) = delete;
  TraceReader& operator=(const TraceReader&) = delete;

  const std::string& meta() const noexcept { return meta_; }
  // The next frame, or nullopt at the end.
  std::optional<TokenFrame> next();

 private:
  std::FILE* f_ = nullptr;
  std::string meta_;
};

struct RingHeader {
  std::uint32_t magic;  // kRingMagic
  std::uint32_t version;
  std::uint32_t frame_size;
  std::uint32_t capacity;
  alignas(64) std::atomic<std::uint64_t> head;  // frames written so far
};

struct RingSlot {
  std::atomic<std::uint64_t> seq;  // frame index + 1 when valid, 0 while written
  TokenFrame frame;
};

inline constexpr std::uint32_t kRingMagic = 0x474E5244;  // "DRNG"

class ShmRing {
 public:
  // Producer: creates (or replaces) /dev/shm/<name> with room for `capacity` frames.
  static ShmRing create(const std::string& name, std::uint32_t capacity);
  // Consumer: maps an existing ring read-only.
  static ShmRing open(const std::string& name);
  ShmRing() = default;
  ~ShmRing();
  ShmRing(ShmRing&& o) noexcept;
  ShmRing& operator=(ShmRing&& o) noexcept;
  ShmRing(const ShmRing&) = delete;
  ShmRing& operator=(const ShmRing&) = delete;

  bool valid() const noexcept { return base_ != nullptr; }
  void push(const TokenFrame& f);
  std::uint64_t head() const noexcept;
  std::uint32_t capacity() const noexcept;
  // Frame `index` if it is still in the ring and was not being overwritten.
  std::optional<TokenFrame> read(std::uint64_t index) const;
  // Removes the shared-memory name (the producer does this at shutdown).
  void unlink();

 private:
  void* base_ = nullptr;
  std::size_t bytes_ = 0;
  std::string name_;
  bool owner_ = false;
};

// Both outputs together; either may be absent.
class Recorder {
 public:
  struct Options {
    std::filesystem::path trace;  // empty: no trace file
    std::string shm_name;         // empty: no shared-memory ring
    std::uint32_t shm_capacity = 4096;
    std::string meta_json = "{}";
  };
  explicit Recorder(const Options& o);
  void push(std::span<const TokenFrame> frames);
  void flush();
  // Starts a new trace file (closing the current one); the ring is kept.
  // Used by the engine process, which writes one trace per run.
  void begin_trace(const std::filesystem::path& path, std::string_view meta_json);
  void end_trace();
  std::uint64_t frames() const noexcept { return n_; }

 private:
  TraceWriter trace_;
  ShmRing ring_;
  std::uint64_t n_ = 0;
};

}  // namespace doli::telemetry
