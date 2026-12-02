#include "tokenizer/tokenizer.h"

#include <algorithm>
#include <array>
#include <limits>
#include <queue>

namespace doli::tok {

// ---------------------------------------------------------------------------
// Unicode classes and UTF-8
// ---------------------------------------------------------------------------

namespace {

struct ClassRange {
  std::uint32_t first;
  std::uint32_t last;
  std::uint8_t cls;
};

constexpr ClassRange kClassRanges[] = {
#include "tokenizer/unicode_classes.inc"
};

enum Cls : std::uint8_t { kOther = 0, kSpace = 1, kNumber = 2, kLetter = 3, kMark = 4 };

std::uint8_t non_ascii_class(std::uint32_t cp) {
  const auto* end = std::end(kClassRanges);
  const auto* it =
      std::upper_bound(std::begin(kClassRanges), end, cp,
                       [](std::uint32_t v, const ClassRange& r) { return v < r.first; });
  if (it == std::begin(kClassRanges)) return kOther;
  --it;
  return cp <= it->last ? it->cls : static_cast<std::uint8_t>(kOther);
}

struct Cpt {
  std::uint32_t cp;
  std::uint32_t offset;  // byte offset in the text
  std::uint8_t cls;
};

// Decodes UTF-8. An invalid byte becomes one "other" codepoint of length 1.
std::vector<Cpt> decode_utf8(std::string_view s) {
  std::vector<Cpt> out;
  out.reserve(s.size());
  std::size_t i = 0;
  while (i < s.size()) {
    const auto b0 = static_cast<unsigned char>(s[i]);
    std::uint32_t cp = b0;
    std::size_t len = 1;
    if (b0 >= 0x80) {
      std::size_t need = 0;
      if ((b0 & 0xE0) == 0xC0) {
        need = 1;
        cp = b0 & 0x1F;
      } else if ((b0 & 0xF0) == 0xE0) {
        need = 2;
        cp = b0 & 0x0F;
      } else if ((b0 & 0xF8) == 0xF0) {
        need = 3;
        cp = b0 & 0x07;
      }
      bool ok = need > 0;
      for (std::size_t k = 1; ok && k <= need; ++k) {
        if (i + k >= s.size()) {
          ok = false;
          break;
        }
        const auto b = static_cast<unsigned char>(s[i + k]);
        if ((b & 0xC0) != 0x80) {
          ok = false;
          break;
        }
        cp = (cp << 6) | (b & 0x3F);
      }
      if (ok) {
        len = need + 1;
      } else {
        cp = 0xFFFD;
        len = 1;
      }
    }
    std::uint8_t cls;
    if (cp < 128) {
      const char c = static_cast<char>(cp);
      if (c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r') {
        cls = kSpace;
      } else if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
        cls = kLetter;
      } else if (c >= '0' && c <= '9') {
        cls = kNumber;
      } else {
        cls = kOther;
      }
    } else if (len == 1 && b0 >= 0x80) {
      cls = kOther;  // invalid byte
    } else {
      cls = non_ascii_class(cp);
    }
    out.push_back({cp, static_cast<std::uint32_t>(i), cls});
    i += len;
  }
  return out;
}

// ---------------------------------------------------------------------------
// GPT-4o split matcher
//
// Regex (llama.cpp's rewrite of the tokenizer.json pattern):
//   A  [^\r\n\p{L}\p{N}]? U* W+ C?
//   B  [^\r\n\p{L}\p{N}]? U+ W* C?
//   C  \p{N}{1,3}
//   D   ?[^\s\p{L}\p{N}]+[\r\n/]*
//   E  \s*[\r\n]+
//   F  \s+(?!\S)
//   G  \s+
// U = letter or mark, but not a-z; W = letter or mark, but not A-Z;
// C = an English contraction ('s 't 're 've 'm 'll 'd, any case).
// Alternatives are tried in order (ECMAScript semantics); quantifiers are
// greedy with backtracking.
// ---------------------------------------------------------------------------

class Splitter {
 public:
  explicit Splitter(const std::vector<Cpt>& c) : c_(c), n_(c.size()) {}

  // Length in codepoints of the match at i (>= 1).
  std::size_t match(std::size_t i) const {
    if (std::size_t e = match_letters(i, false)) return e - i;
    if (std::size_t e = match_letters(i, true)) return e - i;
    if (std::size_t e = match_numbers(i)) return e - i;
    if (std::size_t e = match_punct(i)) return e - i;
    if (std::size_t e = match_newlines(i)) return e - i;
    if (std::size_t e = match_space_not_before_text(i)) return e - i;
    if (std::size_t e = match_space(i)) return e - i;
    return 1;
  }

 private:
  bool is_l(std::size_t i) const { return c_[i].cls == kLetter; }
  bool is_n(std::size_t i) const { return c_[i].cls == kNumber; }
  bool is_m(std::size_t i) const { return c_[i].cls == kMark; }
  bool is_s(std::size_t i) const { return c_[i].cls == kSpace; }
  bool is_crlf(std::size_t i) const { return c_[i].cp == '\r' || c_[i].cp == '\n'; }
  bool is_u(std::size_t i) const {
    return (is_l(i) || is_m(i)) && !(c_[i].cp >= 'a' && c_[i].cp <= 'z');
  }
  bool is_w(std::size_t i) const {
    return (is_l(i) || is_m(i)) && !(c_[i].cp >= 'A' && c_[i].cp <= 'Z');
  }
  bool is_prefix(std::size_t i) const { return !is_crlf(i) && !is_l(i) && !is_n(i); }
  bool is_punct(std::size_t i) const { return !is_s(i) && !is_l(i) && !is_n(i); }

  std::size_t run(std::size_t i, bool (Splitter::*pred)(std::size_t) const) const {
    std::size_t j = i;
    while (j < n_ && (this->*pred)(j)) ++j;
    return j;
  }

  static bool ieq(std::uint32_t cp, char lower) {
    return cp == static_cast<std::uint32_t>(lower) ||
           cp == static_cast<std::uint32_t>(lower - 'a' + 'A');
  }

  // Length of a contraction at i, or 0.
  std::size_t contraction(std::size_t i) const {
    if (i >= n_ || c_[i].cp != '\'') return 0;
    if (i + 1 >= n_) return 0;
    const std::uint32_t a = c_[i + 1].cp;
    if (ieq(a, 's') || ieq(a, 't') || ieq(a, 'm') || ieq(a, 'd')) return 2;
    if (i + 2 >= n_) return 0;
    const std::uint32_t b = c_[i + 2].cp;
    if ((ieq(a, 'r') && ieq(b, 'e')) || (ieq(a, 'v') && ieq(b, 'e')) ||
        (ieq(a, 'l') && ieq(b, 'l'))) {
      return 3;
    }
    return 0;
  }

  // A (upper_first = false) and B (upper_first = true). Returns the end, or 0.
  std::size_t match_letters(std::size_t i, bool upper_first) const {
    for (int with_prefix = 1; with_prefix >= 0; --with_prefix) {
      std::size_t s = i;
      if (with_prefix) {
        if (!is_prefix(i)) continue;
        s = i + 1;
      }
      const std::size_t u_end = run(s, &Splitter::is_u);
      if (upper_first) {
        if (u_end == s) continue;
        const std::size_t w_end = run(u_end, &Splitter::is_w);
        return w_end + contraction(w_end);
      }
      // U* then W+: the longest U prefix that still leaves a W after it.
      for (std::size_t p = u_end + 1; p-- > s;) {
        if (p < n_ && is_w(p)) {
          const std::size_t w_end = run(p, &Splitter::is_w);
          return w_end + contraction(w_end);
        }
      }
    }
    return 0;
  }

  std::size_t match_numbers(std::size_t i) const {
    std::size_t j = i;
    while (j < n_ && j - i < 3 && is_n(j)) ++j;
    return j > i ? j : 0;
  }

  std::size_t match_punct(std::size_t i) const {
    for (int with_space = 1; with_space >= 0; --with_space) {
      std::size_t s = i;
      if (with_space) {
        if (c_[i].cp != ' ') continue;
        s = i + 1;
      }
      if (s >= n_ || !is_punct(s)) continue;
      std::size_t j = run(s, &Splitter::is_punct);
      while (j < n_ && (is_crlf(j) || c_[j].cp == '/')) ++j;
      return j;
    }
    return 0;
  }

  std::size_t match_newlines(std::size_t i) const {
    const std::size_t r = run(i, &Splitter::is_s);
    for (std::size_t k = r; k-- > i;) {
      if (is_crlf(k)) return k + 1;
    }
    return 0;
  }

  std::size_t match_space_not_before_text(std::size_t i) const {
    const std::size_t r = run(i, &Splitter::is_s);
    if (r == i) return 0;
    if (r == n_) return r;
    return r - i >= 2 ? r - 1 : 0;
  }

  std::size_t match_space(std::size_t i) const {
    const std::size_t r = run(i, &Splitter::is_s);
    return r > i ? r : 0;
  }

  const std::vector<Cpt>& c_;
  std::size_t n_;
};

// GPT-2 bytes_to_unicode.
struct ByteMap {
  std::array<std::uint32_t, 256> to_cp{};
  std::unordered_map<std::uint32_t, std::uint8_t> to_byte;

  ByteMap() {
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
      to_cp[static_cast<std::size_t>(b)] =
          printable ? static_cast<std::uint32_t>(b) : static_cast<std::uint32_t>(256 + n++);
      to_byte[to_cp[static_cast<std::size_t>(b)]] = static_cast<std::uint8_t>(b);
    }
  }
};

const ByteMap& byte_map() {
  static const ByteMap m;
  return m;
}

void append_utf8(std::string& out, std::uint32_t cp) {
  if (cp < 0x80) {
    out += static_cast<char>(cp);
  } else if (cp < 0x800) {
    out += static_cast<char>(0xC0 | (cp >> 6));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += static_cast<char>(0xE0 | (cp >> 12));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (cp >> 18));
    out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  }
}

}  // namespace

std::vector<std::string_view> pre_split(std::string_view text) {
  std::vector<std::string_view> out;
  if (text.empty()) return out;
  const auto cpts = decode_utf8(text);
  const Splitter sp(cpts);
  std::size_t i = 0;
  while (i < cpts.size()) {
    const std::size_t len = sp.match(i);
    const std::size_t j = i + len;
    const std::size_t b0 = cpts[i].offset;
    const std::size_t b1 = j < cpts.size() ? cpts[j].offset : text.size();
    out.push_back(text.substr(b0, b1 - b0));
    i = j;
  }
  return out;
}

std::string byte_encode(std::string_view bytes) {
  const auto& m = byte_map();
  std::string out;
  out.reserve(bytes.size() * 2);
  for (char c : bytes) append_utf8(out, m.to_cp[static_cast<unsigned char>(c)]);
  return out;
}

std::string byte_decode(std::string_view encoded) {
  const auto& m = byte_map();
  std::string out;
  for (const auto& c : decode_utf8(encoded)) {
    const auto it = m.to_byte.find(c.cp);
    if (it != m.to_byte.end()) {
      out += static_cast<char>(it->second);
    } else {
      append_utf8(out, c.cp);  // not a byte-level codepoint; keep as text
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

Tokenizer Tokenizer::from_gguf(const gguf::GgufFile& file) {
  const auto model = file.require_string("tokenizer.ggml.model");
  if (model != "gpt2") {
    throw TokenizerError("unsupported tokenizer model '" + std::string(model) + "'");
  }
  const auto& tokens = file.require_array("tokenizer.ggml.tokens");
  const auto& merges = file.require_array("tokenizer.ggml.merges");
  const auto types = file.require_array("tokenizer.ggml.token_type").as_ints();
  if (tokens.strings.empty() || !types || types->size() != tokens.strings.size()) {
    throw TokenizerError("tokenizer: token list and token types disagree");
  }

  Tokenizer t;
  const std::size_t n = tokens.strings.size();
  if (n > static_cast<std::size_t>(std::numeric_limits<Token>::max())) {
    throw TokenizerError("tokenizer: vocabulary too large");
  }
  t.pieces_.reserve(n);
  t.types_.reserve(n);
  t.index_.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    t.pieces_.emplace_back(tokens.strings[i]);
    t.types_.push_back(static_cast<Type>((*types)[i]));
    t.index_.emplace(t.pieces_.back(), static_cast<Token>(i));
    if (t.types_.back() == Type::kControl) t.specials_.push_back(static_cast<Token>(i));
  }
  std::stable_sort(t.specials_.begin(), t.specials_.end(), [&](Token a, Token b) {
    return t.pieces_[static_cast<std::size_t>(a)].size() >
           t.pieces_[static_cast<std::size_t>(b)].size();
  });

  t.merge_rank_.reserve(merges.strings.size());
  for (std::size_t r = 0; r < merges.strings.size(); ++r) {
    t.merge_rank_.emplace(std::string(merges.strings[r]), static_cast<int>(r));
  }

  const auto eos = file.get_int("tokenizer.ggml.eos_token_id");
  t.eos_ = eos ? static_cast<Token>(*eos) : -1;
  return t;
}

bool Tokenizer::is_control(Token t) const noexcept {
  return t >= 0 && static_cast<std::size_t>(t) < types_.size() &&
         types_[static_cast<std::size_t>(t)] == Type::kControl;
}

std::optional<Token> Tokenizer::find(std::string_view text) const {
  const auto it = index_.find(std::string(text));
  if (it == index_.end()) return std::nullopt;
  return it->second;
}

std::string Tokenizer::piece(Token t, bool special) const {
  if (t < 0 || static_cast<std::size_t>(t) >= pieces_.size()) {
    throw TokenizerError("token id out of range: " + std::to_string(t));
  }
  const auto& p = pieces_[static_cast<std::size_t>(t)];
  switch (types_[static_cast<std::size_t>(t)]) {
    case Type::kNormal:
      return byte_decode(p);
    case Type::kControl:
      return special ? p : std::string();
    case Type::kUserDefined:
      return p;
    default:
      return std::string();
  }
}

std::string Tokenizer::decode(std::span<const Token> tokens, bool special) const {
  std::string out;
  for (Token t : tokens) out += piece(t, special);
  return out;
}

void Tokenizer::bpe(std::string_view pre_token, std::vector<Token>& out) const {
  const std::string encoded = byte_encode(pre_token);
  if (const auto it = index_.find(encoded); it != index_.end()) {
    out.push_back(it->second);  // ignore_merges: whole word in vocabulary
    return;
  }

  // Symbols are codepoints of the byte-encoded word, merged by rank
  // (lowest first, leftmost on ties) through a doubly linked list.
  struct Sym {
    std::uint32_t begin, len;
    int prev, next;
  };
  std::vector<Sym> sym;
  {
    std::size_t i = 0;
    while (i < encoded.size()) {
      const auto b = static_cast<unsigned char>(encoded[i]);
      const std::size_t len = b < 0x80 ? 1 : (b >> 5) == 0x6 ? 2 : (b >> 4) == 0xE ? 3 : 4;
      const int idx = static_cast<int>(sym.size());
      sym.push_back(
          {static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(len), idx - 1, idx + 1});
      i += len;
    }
    if (!sym.empty()) sym.back().next = -1;
  }

  struct Bigram {
    int rank;
    int left;
    int right;
    std::uint32_t left_len, right_len;       // detect stale entries
    bool operator<(const Bigram& o) const {  // priority_queue is a max-heap
      return rank != o.rank ? rank > o.rank : left > o.left;
    }
  };
  std::priority_queue<Bigram> queue;
  auto try_add = [&](int left) {
    if (left < 0) return;
    const int right = sym[static_cast<std::size_t>(left)].next;
    if (right < 0) return;
    const auto& l = sym[static_cast<std::size_t>(left)];
    const auto& r = sym[static_cast<std::size_t>(right)];
    std::string key = encoded.substr(l.begin, l.len);
    key += ' ';
    key.append(encoded, r.begin, r.len);
    const auto it = merge_rank_.find(key);
    if (it == merge_rank_.end()) return;
    queue.push({it->second, left, right, l.len, r.len});
  };
  for (int i = 0; i + 1 < static_cast<int>(sym.size()); ++i) try_add(i);

  while (!queue.empty()) {
    const Bigram b = queue.top();
    queue.pop();
    auto& l = sym[static_cast<std::size_t>(b.left)];
    if (l.len != b.left_len || l.next != b.right) continue;  // stale
    auto& r = sym[static_cast<std::size_t>(b.right)];
    if (r.len != b.right_len) continue;
    // Merge r into l.
    l.len += r.len;
    r.len = 0;
    l.next = r.next;
    if (l.next >= 0) sym[static_cast<std::size_t>(l.next)].prev = b.left;
    try_add(l.prev);
    try_add(b.left);
  }

  for (int i = 0; i >= 0 && i < static_cast<int>(sym.size());
       i = sym[static_cast<std::size_t>(i)].next) {
    const auto& s = sym[static_cast<std::size_t>(i)];
    const std::string piece = encoded.substr(s.begin, s.len);
    if (const auto it = index_.find(piece); it != index_.end()) {
      out.push_back(it->second);
      continue;
    }
    // Not in the vocabulary: fall back to one token per byte.
    for (char c : byte_decode(piece)) {
      const auto bt = index_.find(byte_encode(std::string_view(&c, 1)));
      if (bt == index_.end()) throw TokenizerError("tokenizer: byte has no token");
      out.push_back(bt->second);
    }
  }
}

void Tokenizer::encode_plain(std::string_view text, std::vector<Token>& out) const {
  for (const auto piece : pre_split(text)) bpe(piece, out);
}

std::vector<Token> Tokenizer::encode(std::string_view text, bool parse_special) const {
  std::vector<Token> out;
  if (!parse_special || specials_.empty()) {
    encode_plain(text, out);
    return out;
  }
  // Fragments: raw text spans or a control token. Each control token, longest
  // first, splits every raw fragment it occurs in (llama.cpp's
  // tokenizer_st_partition).
  struct Frag {
    bool raw;
    std::size_t begin, len;
    Token token;
  };
  std::vector<Frag> frags{{true, 0, text.size(), -1}};
  for (Token st : specials_) {
    const std::string& s = pieces_[static_cast<std::size_t>(st)];
    if (s.empty()) continue;
    std::vector<Frag> next;
    next.reserve(frags.size());
    for (const auto& f : frags) {
      if (!f.raw) {
        next.push_back(f);
        continue;
      }
      std::size_t pos = f.begin;
      const std::size_t end = f.begin + f.len;
      for (;;) {
        const std::size_t hit = text.substr(0, end).find(s, pos);
        if (hit == std::string_view::npos) {
          if (pos < end) next.push_back({true, pos, end - pos, -1});
          break;
        }
        if (hit > pos) next.push_back({true, pos, hit - pos, -1});
        next.push_back({false, hit, s.size(), st});
        pos = hit + s.size();
      }
    }
    frags = std::move(next);
  }
  for (const auto& f : frags) {
    if (f.raw) {
      encode_plain(text.substr(f.begin, f.len), out);
    } else {
      out.push_back(f.token);
    }
  }
  return out;
}

}  // namespace doli::tok
