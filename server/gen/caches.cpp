#include "gen/caches.h"

#include <algorithm>

namespace doli::server {

std::optional<CachedConversation> TokenCache::get(std::int64_t chat_id) {
  std::lock_guard lock(mu_);
  const auto it = map_.find(chat_id);
  if (it == map_.end()) return std::nullopt;
  touch(chat_id);
  return it->second;
}

void TokenCache::put(std::int64_t chat_id, CachedConversation c) {
  std::lock_guard lock(mu_);
  map_[chat_id] = std::move(c);
  touch(chat_id);
  while (map_.size() > max_ && !lru_.empty()) {
    map_.erase(lru_.back());
    lru_.pop_back();
  }
}

void TokenCache::erase(std::int64_t chat_id) {
  std::lock_guard lock(mu_);
  map_.erase(chat_id);
  lru_.remove(chat_id);
}

void TokenCache::clear() {
  std::lock_guard lock(mu_);
  map_.clear();
  lru_.clear();
}

std::size_t TokenCache::size() const {
  std::lock_guard lock(mu_);
  return map_.size();
}

void TokenCache::touch(std::int64_t chat_id) {
  lru_.remove(chat_id);
  lru_.push_front(chat_id);
}

std::shared_ptr<const json::Value> ImageCache::get(std::int64_t image_id) {
  std::lock_guard lock(mu_);
  const auto it = map_.find(image_id);
  if (it == map_.end()) return nullptr;
  lru_.remove(image_id);
  lru_.push_front(image_id);
  return it->second.img;
}

void ImageCache::put(std::int64_t image_id, std::shared_ptr<const json::Value> img, std::size_t bytes) {
  std::lock_guard lock(mu_);
  if (const auto it = map_.find(image_id); it != map_.end()) {
    bytes_ -= it->second.bytes;
    map_.erase(it);
    lru_.remove(image_id);
  }
  map_.emplace(image_id, Entry{std::move(img), bytes});
  lru_.push_front(image_id);
  bytes_ += bytes;
  while (bytes_ > max_ && lru_.size() > 1) {
    const auto victim = lru_.back();
    lru_.pop_back();
    bytes_ -= map_.at(victim).bytes;
    map_.erase(victim);
  }
}

bool BusyChats::claim(std::int64_t chat_id) {
  std::lock_guard lock(mu_);
  return chats_.insert(chat_id).second;
}

void BusyChats::release(std::int64_t chat_id) {
  std::lock_guard lock(mu_);
  chats_.erase(chat_id);
}

bool BusyChats::busy(std::int64_t chat_id) const {
  std::lock_guard lock(mu_);
  return chats_.count(chat_id) > 0;
}

}  // namespace doli::server
