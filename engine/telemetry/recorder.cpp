#include "telemetry/recorder.h"

#include <cerrno>
#include <cstring>
#include <new>
#include <stdexcept>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace doli::telemetry {

namespace {

constexpr char kTraceMagic[8] = {'D', 'O', 'L', 'I', 'T', 'R', 'C', '\0'};
constexpr std::uint32_t kTraceVersion = 1;
constexpr std::uint32_t kRingVersion = 1;

[[noreturn]] void fail(const std::string& what) {
  throw std::runtime_error(what + ": " + std::strerror(errno));
}

std::string shm_path(const std::string& name) { return name.front() == '/' ? name : "/" + name; }

std::size_t ring_bytes(std::uint32_t capacity) {
  return sizeof(RingHeader) + static_cast<std::size_t>(capacity) * sizeof(RingSlot);
}

}  // namespace

// --- Trace files ------------------------------------------------------------

TraceWriter::TraceWriter(const std::filesystem::path& path, std::string_view meta_json) {
  f_ = std::fopen(path.c_str(), "wb");
  if (!f_) fail("cannot create trace " + path.string());
  // Frames are small; a large buffer keeps writes off the token path.
  std::setvbuf(f_, nullptr, _IOFBF, std::size_t{1} << 20);
  TraceHeader h{};
  std::memcpy(h.magic, kTraceMagic, sizeof h.magic);
  h.version = kTraceVersion;
  h.frame_size = sizeof(TokenFrame);
  h.meta_len = static_cast<std::uint32_t>(meta_json.size());
  if (std::fwrite(&h, sizeof h, 1, f_) != 1 ||
      std::fwrite(meta_json.data(), 1, meta_json.size(), f_) != meta_json.size())
    fail("cannot write trace " + path.string());
}

TraceWriter::~TraceWriter() { close(); }

TraceWriter::TraceWriter(TraceWriter&& o) noexcept : f_(std::exchange(o.f_, nullptr)), n_(o.n_) {}

TraceWriter& TraceWriter::operator=(TraceWriter&& o) noexcept {
  if (this != &o) {
    close();
    f_ = std::exchange(o.f_, nullptr);
    n_ = o.n_;
  }
  return *this;
}

void TraceWriter::write(std::span<const TokenFrame> frames) {
  if (!f_ || frames.empty()) return;
  if (std::fwrite(frames.data(), sizeof(TokenFrame), frames.size(), f_) != frames.size())
    fail("trace write");
  n_ += frames.size();
}

void TraceWriter::flush() {
  if (f_) std::fflush(f_);
}

void TraceWriter::close() {
  if (f_) std::fclose(f_);
  f_ = nullptr;
}

TraceReader::TraceReader(const std::filesystem::path& path) {
  f_ = std::fopen(path.c_str(), "rb");
  if (!f_) fail("cannot open trace " + path.string());
  TraceHeader h{};
  if (std::fread(&h, sizeof h, 1, f_) != 1 || std::memcmp(h.magic, kTraceMagic, 8) != 0)
    throw std::runtime_error("not a Doli trace: " + path.string());
  if (h.version != kTraceVersion || h.frame_size != sizeof(TokenFrame))
    throw std::runtime_error("unsupported trace version or frame size: " + path.string());
  meta_.resize(h.meta_len);
  if (h.meta_len && std::fread(meta_.data(), 1, h.meta_len, f_) != h.meta_len)
    throw std::runtime_error("truncated trace header: " + path.string());
}

TraceReader::~TraceReader() {
  if (f_) std::fclose(f_);
}

std::optional<TokenFrame> TraceReader::next() {
  TokenFrame f;
  if (std::fread(&f, sizeof f, 1, f_) != 1) return std::nullopt;
  return f;
}

// --- Shared-memory ring ---------------------------------------------------------

ShmRing ShmRing::create(const std::string& name, std::uint32_t capacity) {
  if (name.empty() || capacity == 0) throw std::invalid_argument("shm ring: name and capacity");
  ShmRing r;
  r.name_ = shm_path(name);
  r.bytes_ = ring_bytes(capacity);
  ::shm_unlink(r.name_.c_str());
  const int fd = ::shm_open(r.name_.c_str(), O_CREAT | O_RDWR | O_EXCL, 0600);
  if (fd < 0) fail("shm_open " + r.name_);
  if (::ftruncate(fd, static_cast<off_t>(r.bytes_)) != 0) {
    ::close(fd);
    fail("ftruncate " + r.name_);
  }
  r.base_ = ::mmap(nullptr, r.bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  ::close(fd);
  if (r.base_ == MAP_FAILED) {
    r.base_ = nullptr;
    fail("mmap " + r.name_);
  }
  r.owner_ = true;
  // The mapping is zero-filled: every slot's seq starts at 0 (empty).
  auto* h = new (r.base_) RingHeader{};
  h->frame_size = sizeof(TokenFrame);
  h->capacity = capacity;
  h->version = kRingVersion;
  h->head.store(0, std::memory_order_relaxed);
  auto* slots = reinterpret_cast<RingSlot*>(static_cast<char*>(r.base_) + sizeof(RingHeader));
  for (std::uint32_t i = 0; i < capacity; ++i) new (&slots[i].seq) std::atomic<std::uint64_t>(0);
  std::atomic_thread_fence(std::memory_order_release);
  h->magic = kRingMagic;
  return r;
}

ShmRing ShmRing::open(const std::string& name) {
  ShmRing r;
  r.name_ = shm_path(name);
  const int fd = ::shm_open(r.name_.c_str(), O_RDONLY, 0);
  if (fd < 0) fail("shm_open " + r.name_);
  struct stat st {};
  if (::fstat(fd, &st) != 0 || static_cast<std::size_t>(st.st_size) < sizeof(RingHeader)) {
    ::close(fd);
    throw std::runtime_error("shm ring too small: " + r.name_);
  }
  r.bytes_ = static_cast<std::size_t>(st.st_size);
  r.base_ = ::mmap(nullptr, r.bytes_, PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  if (r.base_ == MAP_FAILED) {
    r.base_ = nullptr;
    fail("mmap " + r.name_);
  }
  const auto* h = static_cast<const RingHeader*>(r.base_);
  if (h->magic != kRingMagic || h->version != kRingVersion || h->frame_size != sizeof(TokenFrame) ||
      ring_bytes(h->capacity) > r.bytes_)
    throw std::runtime_error("incompatible shm ring: " + r.name_);
  return r;
}

ShmRing::~ShmRing() {
  if (base_) ::munmap(base_, bytes_);
}

ShmRing::ShmRing(ShmRing&& o) noexcept
    : base_(std::exchange(o.base_, nullptr)),
      bytes_(o.bytes_),
      name_(std::move(o.name_)),
      owner_(std::exchange(o.owner_, false)) {}

ShmRing& ShmRing::operator=(ShmRing&& o) noexcept {
  if (this != &o) {
    if (base_) ::munmap(base_, bytes_);
    base_ = std::exchange(o.base_, nullptr);
    bytes_ = o.bytes_;
    name_ = std::move(o.name_);
    owner_ = std::exchange(o.owner_, false);
  }
  return *this;
}

void ShmRing::unlink() {
  if (!name_.empty()) ::shm_unlink(name_.c_str());
}

std::uint64_t ShmRing::head() const noexcept {
  return static_cast<const RingHeader*>(base_)->head.load(std::memory_order_acquire);
}

std::uint32_t ShmRing::capacity() const noexcept {
  return static_cast<const RingHeader*>(base_)->capacity;
}

void ShmRing::push(const TokenFrame& f) {
  auto* h = static_cast<RingHeader*>(base_);
  const std::uint64_t i = h->head.load(std::memory_order_relaxed);
  auto* slot =
      reinterpret_cast<RingSlot*>(static_cast<char*>(base_) + sizeof(RingHeader)) + i % h->capacity;
  slot->seq.store(0, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);
  std::memcpy(&slot->frame, &f, sizeof f);
  slot->seq.store(i + 1, std::memory_order_release);
  h->head.store(i + 1, std::memory_order_release);
}

std::optional<TokenFrame> ShmRing::read(std::uint64_t index) const {
  const auto* h = static_cast<const RingHeader*>(base_);
  const auto* slot =
      reinterpret_cast<const RingSlot*>(static_cast<const char*>(base_) + sizeof(RingHeader)) +
      index % h->capacity;
  const std::uint64_t s1 = slot->seq.load(std::memory_order_acquire);
  if (s1 != index + 1) return std::nullopt;
  TokenFrame f;
  std::memcpy(&f, &slot->frame, sizeof f);
  std::atomic_thread_fence(std::memory_order_acquire);
  if (slot->seq.load(std::memory_order_relaxed) != s1) return std::nullopt;
  return f;
}

// --- Recorder -------------------------------------------------------------------

Recorder::Recorder(const Options& o) {
  if (!o.trace.empty()) trace_ = TraceWriter(o.trace, o.meta_json);
  if (!o.shm_name.empty()) ring_ = ShmRing::create(o.shm_name, o.shm_capacity);
}

void Recorder::push(std::span<const TokenFrame> frames) {
  trace_.write(frames);
  if (ring_.valid()) {
    for (const auto& f : frames) ring_.push(f);
  }
  n_ += frames.size();
}

void Recorder::flush() { trace_.flush(); }

void Recorder::begin_trace(const std::filesystem::path& path, std::string_view meta_json) {
  trace_ = TraceWriter(path, meta_json);
}

void Recorder::end_trace() { trace_.close(); }

}  // namespace doli::telemetry
