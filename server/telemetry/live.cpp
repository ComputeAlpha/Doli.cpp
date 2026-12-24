#include "telemetry/live.h"

#include <algorithm>
#include <chrono>
#include <deque>
#include <optional>

#include "common/log.h"
#include "telemetry/devices.h"
#include "telemetry/recorder.h"

namespace doli::server {

namespace tel = doli::telemetry;
using Clock = std::chrono::steady_clock;

namespace {

template <typename T, typename F>
json::Value arr(const T* v, int n, F conv) {
  json::Array a;
  a.reserve(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) a.emplace_back(conv(v[i]));
  return json::Value(std::move(a));
}

double f32(float x) { return static_cast<double>(x); }
double f16(std::uint16_t x) { return static_cast<double>(tel::half_to_float(x)); }
std::int64_t u8(std::uint8_t x) { return x; }

}  // namespace

json::Value frame_json(const tel::TokenFrame& f) {
  json::Value v = json::Object{};
  v.set("pos", static_cast<std::int64_t>(f.pos));
  v.set("token", static_cast<std::int64_t>(f.token));
  v.set("next", static_cast<std::int64_t>(f.next));
  v.set("flags", static_cast<std::int64_t>(f.flags));
  json::Value mtp = json::Object{};
  mtp.set("len", static_cast<std::int64_t>(f.mtp_len));
  mtp.set("accepted", static_cast<std::int64_t>(f.mtp_accepted));
  mtp.set("row", static_cast<std::int64_t>(f.mtp_row));
  v.set("mtp", mtp);
  v.set("t2_layers", static_cast<std::int64_t>(f.t2_layers));
  v.set("kv_host_blocks", static_cast<std::int64_t>(f.kv_host_blocks));
  v.set("stage_ms", arr(f.stage_ms, tel::kNumStages, f32));
  v.set("hop_ms", arr(f.hop_ms, 2, f32));
  v.set("round_ms", f32(f.round_ms));
  v.set("version", static_cast<std::int64_t>(f.version));
  if (f.version == tel::kFrameVersion2) {
    // Qwen4 (telemetry.md, version 2): 40 visits, cold experts per visit,
    // QSA host rows; Tier B adds QSA entropy and selection by distance.
    const tel::TokenFrameV2 g = tel::as_v2(f);
    json::Array experts, gates;
    for (int i = 0; i < tel::kQwen4Visits; ++i) {
      experts.emplace_back(arr(g.expert[i], tel::kExpertsUsed, u8));
      gates.emplace_back(arr(g.gate[i], tel::kExpertsUsed, f16));
    }
    v.set("experts", json::Value(std::move(experts)));
    v.set("gates", json::Value(std::move(gates)));
    v.set("router_entropy", arr(g.router_entropy, tel::kQwen4Visits, f16));
    v.set("cold", arr(g.cold, tel::kQwen4Visits, u8));
    v.set("qsa_host_rows", arr(g.qsa_host_rows, tel::kQsaLayers, [](std::uint32_t x) { return static_cast<std::int64_t>(x); }));
    if (f.flags & tel::kTierB) {
      v.set("resid_norm", arr(g.resid_norm, tel::kQwen4Visits, f32));
      json::Array ae, sel;
      for (int q = 0; q < tel::kQsaLayers; ++q) {
        ae.emplace_back(arr(g.attn_entropy[q], tel::kQsaHeads, f16));
        sel.emplace_back(arr(g.qsa_select[q], tel::kQsaDistBins, f16));
      }
      v.set("attn_entropy", json::Value(std::move(ae)));
      v.set("qsa_select", json::Value(std::move(sel)));
      v.set("kv_rows_vram", static_cast<std::int64_t>(g.kv_rows_vram));
      v.set("kv_rows_host", static_cast<std::int64_t>(g.kv_rows_host));
      v.set("kv_rows", static_cast<std::int64_t>(g.kv_rows));
    }
    return v;
  }
  json::Array experts, gates;
  for (int i = 0; i < tel::kVisits; ++i) {
    experts.emplace_back(arr(f.expert[i], tel::kExpertsUsed, u8));
    gates.emplace_back(arr(f.gate[i], tel::kExpertsUsed, f16));
  }
  v.set("experts", json::Value(std::move(experts)));
  v.set("gates", json::Value(std::move(gates)));
  v.set("router_entropy", arr(f.router_entropy, tel::kVisits, f16));
  if (f.flags & tel::kTierB) {
    v.set("resid_norm", arr(f.resid_norm, tel::kVisits, f32));
    json::Array ld;
    for (int p = 0; p < tel::kLoopDeltas; ++p) ld.emplace_back(arr(f.loop_delta[p], tel::kCoreLayers, f32));
    v.set("loop_delta", json::Value(std::move(ld)));
    json::Array ae;
    for (int g = 0; g < tel::kGlobalVisits; ++g) ae.emplace_back(arr(f.attn_entropy[g], tel::kHeads, f16));
    v.set("attn_entropy", json::Value(std::move(ae)));
    v.set("kv_rows", static_cast<std::int64_t>(f.kv_rows));
  }
  return v;
}

LiveFeed::LiveFeed(Source src, DeviceMonitor* devices, int fps)
    : src_(std::move(src)), devices_(devices), fps_(std::clamp(fps, 1, 120)) {
  last_stats_ = json::Object{};
}

LiveFeed::~LiveFeed() { stop(); }

void LiveFeed::start() {
  if (thread_.joinable()) return;
  quit_ = false;
  thread_ = std::thread([this] { run(); });
}

void LiveFeed::stop() {
  quit_ = true;
  wake_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void LiveFeed::set_fps(int fps) { fps_ = std::clamp(fps, 1, 120); }

int LiveFeed::subscribe(Subscriber s) {
  std::lock_guard lock(mu_);
  const int id = next_id_++;
  subs_.emplace(id, std::move(s));
  return id;
}

void LiveFeed::unsubscribe(int id) {
  std::lock_guard lock(mu_);
  subs_.erase(id);
}

std::size_t LiveFeed::subscribers() const {
  std::lock_guard lock(mu_);
  return subs_.size();
}

json::Value LiveFeed::last_stats() const {
  std::lock_guard lock(mu_);
  return last_stats_;
}

void LiveFeed::publish(const std::string& event, const json::Value& data) {
  std::map<int, Subscriber> subs;
  {
    std::lock_guard lock(mu_);
    if (event == "stats") last_stats_ = data;
    subs = subs_;
  }
  for (auto& [id, s] : subs) s(event, data);
}

void LiveFeed::run() {
  tel::ShmRing ring;
  std::int64_t generation = -1;
  std::uint64_t next = 0;
  std::uint64_t seen = 0, lost = 0, since_publish = 0;
  std::optional<tel::TokenFrame> latest;
  std::deque<Clock::time_point> arrivals;  // frames of the last second
  auto last_open_try = Clock::time_point{};
  auto last_frame_pub = Clock::time_point{};
  auto last_stats = Clock::time_point{};

  while (!quit_) {
    const auto now = Clock::now();
    const std::int64_t g = src_.engine_generation ? src_.engine_generation() : 0;
    if (g != generation) {
      ring = tel::ShmRing();
      generation = g;
      last_open_try = {};
    }
    if (!ring.valid() && g > 0 && now - last_open_try > std::chrono::seconds(1)) {
      last_open_try = now;
      try {
        ring = tel::ShmRing::open(src_.ring_name);
        next = ring.head();  // live view: start at the newest frame
      } catch (const std::exception&) {
        // The engine creates the ring when it is ready; try again later.
      }
    }
    if (ring.valid()) {
      const std::uint64_t head = ring.head();
      if (head < next) next = head;  // a new ring under the same name
      if (head - next > ring.capacity()) {
        lost += head - next - ring.capacity();
        next = head - ring.capacity();
      }
      for (; next < head; ++next) {
        if (auto f = ring.read(next)) {
          latest = *f;
          ++seen;
          ++since_publish;
          arrivals.push_back(now);
        } else {
          ++lost;
        }
      }
    }
    while (!arrivals.empty() && now - arrivals.front() > std::chrono::seconds(1)) arrivals.pop_front();

    const auto frame_interval = std::chrono::milliseconds(1000 / std::max(1, fps_.load()));
    if (latest && since_publish > 0 && now - last_frame_pub >= frame_interval) {
      json::Value f = frame_json(*latest);
      f.set("skipped", static_cast<std::int64_t>(since_publish - 1));
      since_publish = 0;
      last_frame_pub = now;
      publish("frame", f);
    }
    if (now - last_stats >= std::chrono::seconds(1)) {
      last_stats = now;
      json::Value s = json::Object{};
      s.set("tps", static_cast<std::int64_t>(arrivals.size()));
      s.set("frames", static_cast<std::int64_t>(seen));
      s.set("lost", static_cast<std::int64_t>(lost));
      s.set("ring", ring.valid());
      s.set("devices", devices_ ? devices_->read_json() : json::Value(json::Array{}));
      if (src_.engines) s.set("engines", src_.engines());
      publish("stats", s);
    }
    std::unique_lock lock(wake_mu_);
    wake_.wait_for(lock, std::min<std::chrono::milliseconds>(frame_interval, std::chrono::milliseconds(20)),
                   [this] { return quit_.load(); });
  }
}

}  // namespace doli::server
