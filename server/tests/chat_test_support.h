#pragma once
// Shared by the chat turn tests: an EventStream that records events.

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "common/json.h"
#include "gen/serving.h"

namespace doli::server {

// Collects events; thread-safe.
class Collector : public EventStream {
 public:
  bool send(const std::string& event, const json::Value& data) override {
    std::lock_guard lock(mu_);
    if (closed_) return true;
    events_.emplace_back(event, data);
    cv_.notify_all();
    return !gone_;
  }
  void close() override {
    std::lock_guard lock(mu_);
    closed_ = true;
    cv_.notify_all();
  }
  void go_away() {
    std::lock_guard lock(mu_);
    gone_ = true;
  }
  bool wait_closed(std::chrono::milliseconds t) {
    std::unique_lock lock(mu_);
    return cv_.wait_for(lock, t, [this] { return closed_; });
  }
  bool wait_event(const std::string& name, std::chrono::milliseconds t) {
    std::unique_lock lock(mu_);
    return cv_.wait_for(lock, t, [&] {
      for (const auto& e : events_)
        if (e.first == name) return true;
      return false;
    });
  }
  std::vector<std::pair<std::string, json::Value>> events() {
    std::lock_guard lock(mu_);
    return events_;
  }
  std::vector<std::string> names() {
    std::vector<std::string> n;
    for (const auto& e : events()) n.push_back(e.first);
    return n;
  }
  json::Value last(const std::string& name) {
    json::Value v;
    for (const auto& e : events())
      if (e.first == name) v = e.second;
    return v;
  }
  std::string text(const std::string& name) {
    std::string s;
    for (const auto& e : events())
      if (e.first == name) s += e.second.at("text").as_string();
    return s;
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<std::pair<std::string, json::Value>> events_;
  bool closed_ = false, gone_ = false;
};

}  // namespace doli::server
