#pragma once
// In-memory state shared by the generation jobs and the HTTP handlers.
//
// TokenCache: per chat, the conversation as the engine saw it (prompt and
// output token ids). The next turn's prompt is that plus the new user turn,
// so the engine reuses its held prefix exactly (ipc.md "Prefix reuse"). The
// cache is a shortcut, not state: on a miss the server renders the chat
// from the database.
//
// ImageCache: decoded, resized images by image id (LRU by bytes); every
// turn resends all images of the chat.
//
// BusyChats: a chat runs one turn at a time, so a new message is refused
// while the chat has one queued or running.

#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "common/json.h"

namespace doli::server {

struct CachedConversation {
  std::vector<std::int32_t> tokens;  // prompt + output (+ closing tokens)
  std::int64_t last_message_id = 0;  // the newest message the tokens cover
  std::size_t message_count = 0;     // messages covered (system prompt excluded)
  std::string prefix_key;            // system prompt version, reasoning effort, engine mode
};

class TokenCache {
 public:
  explicit TokenCache(std::size_t max_chats = 32) : max_(max_chats) {}
  std::optional<CachedConversation> get(std::int64_t chat_id);
  void put(std::int64_t chat_id, CachedConversation c);
  void erase(std::int64_t chat_id);
  void clear();
  std::size_t size() const;

 private:
  void touch(std::int64_t chat_id);  // with mu_ held
  const std::size_t max_;
  mutable std::mutex mu_;
  std::map<std::int64_t, CachedConversation> map_;
  std::list<std::int64_t> lru_;  // front: most recent
};

class ImageCache {
 public:
  explicit ImageCache(std::size_t max_bytes = 256u << 20) : max_(max_bytes) {}
  // The ipc.md image object ({"width", "height", "rgb"}), or null.
  std::shared_ptr<const json::Value> get(std::int64_t image_id);
  void put(std::int64_t image_id, std::shared_ptr<const json::Value> img, std::size_t bytes);

 private:
  const std::size_t max_;
  std::mutex mu_;
  struct Entry {
    std::shared_ptr<const json::Value> img;
    std::size_t bytes;
  };
  std::map<std::int64_t, Entry> map_;
  std::list<std::int64_t> lru_;
  std::size_t bytes_ = 0;
};

class BusyChats {
 public:
  // False when the chat already has a turn.
  bool claim(std::int64_t chat_id);
  void release(std::int64_t chat_id);
  bool busy(std::int64_t chat_id) const;

 private:
  mutable std::mutex mu_;
  std::set<std::int64_t> chats_;
};

}  // namespace doli::server
