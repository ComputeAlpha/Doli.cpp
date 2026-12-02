#pragma once

// Byte-level BPE tokenizer for Inkling 2 (GGUF tokenizer.ggml.model = gpt2,
// pre = inkling2). Matches llama.cpp build 12779:
//   - GPT-4o pre-tokenizer split (see pre_split),
//   - ignore_merges: a pre-token that is itself a vocabulary entry is emitted
//     whole, otherwise BPE merges by rank,
//   - control tokens are recognised in text only when parse_special is set,
//     longest token first.

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gguf/gguf.h"

namespace doli::tok {

using Token = std::int32_t;

class TokenizerError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class Tokenizer {
 public:
  // Reads vocabulary, merges and token types from GGUF metadata. Copies what
  // it needs; the file may be closed afterwards.
  static Tokenizer from_gguf(const gguf::GgufFile& file);

  std::vector<Token> encode(std::string_view text, bool parse_special) const;

  // Text of one token. Control tokens render as their text only when
  // `special` is set, otherwise as "".
  std::string piece(Token t, bool special = false) const;
  std::string decode(std::span<const Token> tokens, bool special = false) const;

  std::size_t vocab_size() const noexcept { return pieces_.size(); }
  Token eos() const noexcept { return eos_; }
  bool is_control(Token t) const noexcept;
  // Token id of an exact vocabulary entry (in its stored, byte-encoded form
  // for normal tokens, literal text for control tokens).
  std::optional<Token> find(std::string_view text) const;

 private:
  enum class Type : std::uint8_t {
    kNormal = 1,
    kUnknown = 2,
    kControl = 3,
    kUserDefined = 4,
    kUnused = 5,
    kByte = 6
  };

  void bpe(std::string_view pre_token, std::vector<Token>& out) const;
  void encode_plain(std::string_view text, std::vector<Token>& out) const;

  std::vector<std::string> pieces_;  // vocabulary entries as stored
  std::vector<Type> types_;
  std::unordered_map<std::string, Token> index_;
  std::unordered_map<std::string, int> merge_rank_;  // "left right" -> rank
  std::vector<Token> specials_;                      // control tokens, longest text first
  Token eos_ = -1;
};

// GPT-4o pre-tokenizer split, as llama.cpp runs it (std::regex over text in
// which each non-ASCII codepoint is collapsed to its Unicode category).
// Returns the pieces in order; their concatenation is the input.
std::vector<std::string_view> pre_split(std::string_view text);

// GPT-2 byte <-> printable-codepoint mapping used by byte-level BPE.
std::string byte_encode(std::string_view bytes);
std::string byte_decode(std::string_view encoded);

}  // namespace doli::tok
