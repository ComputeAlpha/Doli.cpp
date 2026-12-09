#pragma once
// Live telemetry for GET /api/live (spec 6, 7.3): a thread reads the LLM
// engine's shared-memory ring (docs/contracts/telemetry.md) and publishes
//
//   frame   the newest frame, at most `fps` times a second, with the number
//           of frames since the previous one ("skipped")
//   stats   once a second: decode tokens/s over the last second, frames
//           seen, frames lost to ring overruns, devices (NVML), engines
//
// Subscribers are called on the feed thread and must not block.
// The ring is reopened whenever the engine process changes (restart).

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>

#include "common/json.h"
#include "telemetry/frame.h"

namespace doli::server {

class DeviceMonitor;

// One frame as JSON (all fields; Tier B fields only when flagged).
json::Value frame_json(const doli::telemetry::TokenFrame& f);

class LiveFeed {
 public:
  struct Source {
    std::string ring_name;  // shm name the engine publishes (without /dev/shm)
    // Identifies the engine process (changes on restart); 0 when none runs.
    std::function<std::int64_t()> engine_generation;
    // Extra fields for the stats event (engine states); may be empty.
    std::function<json::Value()> engines;
  };
  using Subscriber = std::function<void(const std::string& event, const json::Value& data)>;

  LiveFeed(Source src, DeviceMonitor* devices, int fps);
  ~LiveFeed();
  LiveFeed(const LiveFeed&) = delete;
  LiveFeed& operator=(const LiveFeed&) = delete;

  void start();
  void stop();
  void set_fps(int fps);

  int subscribe(Subscriber s);
  void unsubscribe(int id);
  std::size_t subscribers() const;

  // Latest stats event (also when nobody subscribes).
  json::Value last_stats() const;

 private:
  void run();
  void publish(const std::string& event, const json::Value& data);

  Source src_;
  DeviceMonitor* devices_;
  std::atomic<int> fps_;
  std::thread thread_;
  std::atomic<bool> quit_{false};
  std::mutex wake_mu_;
  std::condition_variable wake_;
  mutable std::mutex mu_;
  std::map<int, Subscriber> subs_;
  int next_id_ = 1;
  json::Value last_stats_;
};

}  // namespace doli::server
