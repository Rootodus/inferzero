// Token sampling of tools/server.cpp (its own header so that tests/test_sampler.cpp can test it on the CPU alone):
// temperature, top_k, top_p, min_p, the OpenAI presence / frequency penalties and logit_bias, llama.cpp's
// repeat_penalty, and constrained output (sample_allowed: only tokens a predicate allows).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct SamplingParams {
  float temperature = 1.0f, top_p = 0.95f, min_p = 0.0f, presence_penalty = 0.0f;
  // OpenAI frequency_penalty: subtracted once per earlier occurrence in the generated text; presence_penalty:
  // subtracted once from every token that occurs in it; llama.cpp repeat_penalty: a positive logit divided by it, a
  // negative one multiplied, for tokens among the last repeat_last_n generated (-1: all of them, 0: none)
  float frequency_penalty = 0.0f, repeat_penalty = 1.0f;
  int repeat_last_n = 64;
  // (0: 256 candidates in sample(), 40 in sample_allowed(), the server's default when a GGUF says 0; -1: no top-k,
  //  every token within 40 temperatures of the best (the rest is < e^-40 each), what a client's top_k: 0 asks for)
  int top_k = 20;
  uint64_t seed = 0;
  bool has_seed = false;  // (seed 0 is a seed too when set: OpenAI's seed: 0 is reproducible; else 0 = random)
  // OpenAI logit_bias: token id -> added to its logit; -100 or less bans the token (never drawn, greedy included)
  std::vector<std::pair<int, float>> logit_bias;
};

class Sampler {
 public:
  // the logit of a banned token (logit_bias <= -100), set after every penalty; sample() and sample_allowed() never
  // pick it while any other token is left
  static constexpr float kBanned = -1e30f;
  explicit Sampler(const SamplingParams& p) : p_(p), rng_(p.has_seed || p.seed ? p.seed : std::random_device{}()) {
    for (const auto& [t, b] : p_.logit_bias) bans_ = bans_ || b <= -100.0f;
  }
  // (the server: Qwen's reasoning has its own; `exempt`, when given, holds 1 for each token the presence penalty
  //  leaves alone; it must outlive the calls that follow)
  void set_presence_penalty(float v, const std::vector<uint8_t>* exempt = nullptr) {
    p_.presence_penalty = v;
    pp_exempt_ = exempt;
  }
  int sample(const std::vector<float>& raw, const std::vector<int>& recent) {
    if (raw.empty()) throw std::runtime_error("sampler: no logits");  // (the candidates below would be empty)
    const std::vector<float>& logits = adjusted(raw, recent);
    if (p_.temperature <= 0.0f) return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    const int V = (int)logits.size();
    int k = p_.top_k > 0 ? std::min<int>(p_.top_k, V) : 256;
    std::vector<std::pair<float, int>> c;
    // Only the top k logits (penalties included) are drawn from. Candidates: tokens within 40 temperatures of the
    // best logit. When at least k of them are found, they contain the exact top k: the result is the same as sorting
    // the whole vocabulary, without building a pair for each of its ~262K entries per token.
    const float best = *std::max_element(logits.begin(), logits.end()), thr = best - 40.0f * p_.temperature;
    for (int i = 0; i < V; ++i)
      if (logits[i] >= thr) c.push_back({logits[i], i});
    if (p_.top_k < 0) k = (int)c.size();  // (no top-k: all the candidates, never fewer than one: the best is there)
    if ((int)c.size() < k) {  // not enough: the whole vocabulary
      c.clear();
      c.reserve(V);
      for (int i = 0; i < V; ++i) c.push_back({logits[i], i});
    }
    return draw(c, k);
  }
  // The tokens whose logits adjusted() may change (the logit bias, the penalties' recent tokens), ascending and
  // unique: sample_sparse() needs their raw logits whatever their value.
  std::vector<int> touched(const std::vector<int>& recent, int V) const {
    std::vector<int> t;
    for (const auto& [tok, b] : p_.logit_bias)
      if (tok >= 0 && tok < V) t.push_back(tok);
    const bool fp = p_.frequency_penalty != 0.0f, pp = p_.presence_penalty != 0.0f;
    if (fp || pp) {
      for (int tok : recent)
        if (tok >= 0 && tok < V) t.push_back(tok);
    } else if (rp_on()) {
      const size_t n = p_.repeat_last_n < 0 ? recent.size() : std::min(recent.size(), (size_t)p_.repeat_last_n);
      for (size_t i = recent.size() - n; i < recent.size(); ++i)
        if (recent[i] >= 0 && recent[i] < V) t.push_back(recent[i]);
    }
    std::sort(t.begin(), t.end());
    t.erase(std::unique(t.begin(), t.end()), t.end());
    return t;
  }
  // One row of logits in the GPU's compacted form (docs/design-step-waits.md step 5): every token whose raw logit is
  // >= cut, ascending, and the raw logits of the touched() tokens. complete false: the GPU saw a NaN or more
  // candidates than were read, so only the full row can be sampled.
  struct SparseRow {
    int V = 0;
    float cut = 0.0f;
    bool complete = false;
    std::vector<std::pair<int, float>> cand;   // (token, raw logit), token ascending, raw >= cut
    std::vector<std::pair<int, float>> extra;  // (token, raw logit), token ascending: the touched() tokens
    // the caller's own change of a logit before sampling (the server's tool_choice none), as on the full row
    void set(int t, float v) {
      bool found = false;
      for (auto* l : {&cand, &extra}) {
        auto it = std::lower_bound(l->begin(), l->end(), t, [](const std::pair<int, float>& a, int b) { return a.first < b; });
        if (it != l->end() && it->first == t) { it->second = v; found = true; }
      }
      // (a token in neither has a raw logit below cut; a value below cut keeps it out, a higher one would need it in)
      if (!found && !(v < cut)) complete = false;
    }
  };
  // sample() from a compacted row: true and the token in `out` when the row holds every token sample() would look
  // at, the same token and the same random draws; false (nothing drawn) when the full row is needed. The candidates
  // are those of sample(): every token whose adjusted logit is >= best - 40 T, in token order, so its partial_sort
  // gets the same input. Proven complete when that threshold is >= the GPU's cut (every token outside the row has a
  // raw logit below it, and is not touched, so its adjusted logit is its raw one).
  bool sample_sparse(const SparseRow& s, const std::vector<int>& recent, int& out) {
    if (!s.complete || s.V <= 0) return why("a NaN or more candidates than read");
    const std::vector<int> tch = touched(recent, s.V);
    // the touched tokens' adjusted logits, by the operations of adjusted() in its order
    sp_t_.clear();
    {
      const bool fp = p_.frequency_penalty != 0.0f, rp = rp_on(), pp = p_.presence_penalty != 0.0f;
      std::unordered_map<int, int> cnt;
      std::unordered_set<int> last, seen;
      if (fp)
        for (int t : recent) ++cnt[t];
      if (rp) {
        const size_t n = p_.repeat_last_n < 0 ? recent.size() : std::min(recent.size(), (size_t)p_.repeat_last_n);
        last.insert(recent.end() - n, recent.end());
      }
      if (pp) seen.insert(recent.begin(), recent.end());
      size_t e = 0;
      for (int t : tch) {
        while (e < s.extra.size() && s.extra[e].first < t) ++e;
        if (e == s.extra.size() || s.extra[e].first != t) return why("a touched token not gathered");
        float v = s.extra[e].second;
        for (const auto& [bt, b] : p_.logit_bias)
          if (bt == t && b > -100.0f) v += b;
        if (fp) {
          auto it = cnt.find(t);
          if (it != cnt.end()) v -= p_.frequency_penalty * (float)it->second;
        }
        if (rp && last.count(t)) v = v > 0.0f ? v / p_.repeat_penalty : v * p_.repeat_penalty;
        if (pp && seen.count(t) && !(pp_exempt_ && (size_t)t < pp_exempt_->size() && (*pp_exempt_)[(size_t)t]))
          v -= p_.presence_penalty;
        for (const auto& [bt, b] : p_.logit_bias)
          if (bt == t && b <= -100.0f) v = kBanned;
        sp_t_.push_back({t, v});
      }
    }
    // every token that may reach the threshold, in token order: the untouched candidates and the touched tokens
    sp_m_.clear();
    size_t j = 0;
    for (const auto& [t, v] : s.cand) {
      while (j < sp_t_.size() && sp_t_[j].first < t) sp_m_.push_back(sp_t_[j++]);
      if (j < sp_t_.size() && sp_t_[j].first == t) continue;  // (touched: its adjusted logit comes in its turn)
      sp_m_.push_back({t, v});
    }
    while (j < sp_t_.size()) sp_m_.push_back(sp_t_[j++]);
    if (sp_m_.empty()) return why("an empty row");
    size_t at = 0;  // (the first maximum, as max_element)
    for (size_t i = 1; i < sp_m_.size(); ++i)
      if (sp_m_[at].second < sp_m_[i].second) at = i;
    const float best = sp_m_[at].second;
    if (p_.temperature <= 0.0f) {
      if (!(best >= s.cut)) return why("the best below the cut");
      out = sp_m_[at].first;
      return true;
    }
    const float thr = best - 40.0f * p_.temperature;
    std::vector<std::pair<float, int>> c;
    if (thr >= s.cut) {
      for (const auto& [t, v] : sp_m_)
        if (v >= thr) c.push_back({v, t});
      const int k = p_.top_k > 0 ? std::min<int>(p_.top_k, s.V) : p_.top_k < 0 ? (int)c.size() : 256;
      if ((int)c.size() >= k) {
        out = draw(c, k);
        return true;
      }
      // (sample() sorts the whole vocabulary there: the rule below may still hold)
    }
    // A cut above the threshold (a smaller delta): with a top k, the draw sees only the k most likely tokens, sorted.
    // When the row holds at least k tokens at or above the cut and the k + 1 most likely of them (k when no more are
    // at or above it) are all different, those k are the vocabulary's k most likely in the one order partial_sort
    // can give them, whatever else its input holds: the same draw. Equal logits there: their order depends on the
    // input, so the full row.
    if (p_.top_k < 0) return why("no top k: the 40 T window past the cut");
    const int k = p_.top_k > 0 ? std::min<int>(p_.top_k, s.V) : 256;
    c.clear();
    for (const auto& [t, v] : sp_m_)
      if (v >= s.cut) c.push_back({v, t});
    if ((int)c.size() < k) return why("fewer than top k at the cut");
    const size_t m = std::min(c.size(), (size_t)k + 1);
    std::partial_sort(c.begin(), c.begin() + m, c.end(), [](auto& a, auto& b) { return a.first > b.first; });
    for (size_t i = 1; i < m; ++i)
      if (!(c[i - 1].first > c[i].first)) return why("equal logits in the top k");
    c.resize(k);
    out = draw(c, k);
    return true;
  }
  float temperature() const { return p_.temperature; }
  // a penalty may change some recent token's logit (touched() then names recent tokens, not the bias's alone)
  bool penalizes() const { return p_.frequency_penalty != 0.0f || p_.presence_penalty != 0.0f || rp_on(); }
  const char* sparse_why() const { return sp_why_; }  // (why the last sample_sparse() needed the full row)

 private:
  bool rp_on() const { return p_.repeat_penalty != 1.0f && p_.repeat_penalty > 0.0f && p_.repeat_last_n != 0; }
  // sample()'s draw from its candidates `c` (at least k): the top k by partial_sort, top_p / min_p, one random draw
  int draw(std::vector<std::pair<float, int>>& c, int k) {
    std::partial_sort(c.begin(), c.begin() + k, c.end(), [](auto& a, auto& b) { return a.first > b.first; });
    if (bans_)  // (banned tokens are in the top k only when few others are: never drawn)
      while (k > 1 && c[k - 1].first <= kBanned) --k;
    c.resize(k);
    const float mx = c[0].first;
    double z = 0;
    std::vector<double> pr(k);
    for (int i = 0; i < k; ++i) z += pr[i] = std::exp((c[i].first - mx) / p_.temperature);
    int n = k;
    double cum = 0;
    for (int i = 0; i < k; ++i) {
      pr[i] /= z;
      if (p_.min_p > 0 && pr[i] < p_.min_p * pr[0]) { n = std::max(1, i); break; }
      cum += pr[i];
      if (cum >= p_.top_p) { n = i + 1; break; }
    }
    double tot = 0;
    for (int i = 0; i < n; ++i) tot += pr[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng_);
    for (int i = 0; i < n; ++i) {
      r -= pr[i];
      if (r <= 0) return c[i].second;
    }
    return c[n - 1].second;
  }

 public:
  // A token the predicate allows (constrained output), drawn like sample() from the allowed ones: candidates are
  // tested from the most likely down until top_k (1 when greedy) are found. -1 when no token is allowed. Banned
  // tokens are never tested.
  int sample_allowed(const std::vector<float>& raw, const std::vector<int>& recent, const std::function<bool(int)>& ok) {
    const std::vector<float>& logits = adjusted(raw, recent);
    const int V = (int)logits.size();
    if (V == 0) return -1;
    const int need = p_.temperature <= 0.0f ? 1 : (p_.top_k > 0 ? std::min(p_.top_k, V) : p_.top_k < 0 ? V : 40);
    auto gt = [&](int a, int b) { return logits[a] > logits[b]; };
    // The `head` most likely tokens from one pass over the logits, without an index array of the whole vocabulary.
    // The order (ties included) and so the predicate's calls are those of std::partial_sort over such an array
    // (head, then the rest sorted when they hold too few allowed tokens), the earlier implementation: the same heap
    // steps as MSVC's partial_sort (make_heap on the first head, each later token that beats the top replaces it,
    // sort_heap), with the replaced tops recorded so that the rest can be rebuilt as it would have been.
    const int head = std::min(V, 512);
    heap_.resize(head);
    for (int i = 0; i < head; ++i) heap_[i] = i;
    std::make_heap(heap_.begin(), heap_.end(), gt);
    out_.clear();
    for (int i = head; i < V; ++i)
      if (gt(i, heap_[0])) {
        out_.push_back({i, heap_[0]});
        replace_top(i, gt);
      }
    std::sort_heap(heap_.begin(), heap_.end(), gt);
    std::vector<int> c;
    for (int r = 0; r < V && (int)c.size() < need; ++r) {
      if (r == head) {  // too few allowed among them: the rest of the vocabulary, sorted (scratch buffer)
        // (unless the rest is negligible: allowed tokens were found and even the most likely of the rest (at most the
        //  head's last) is e^-20 below the first of them after temperature, so none could be drawn (each < 2e-9 of
        //  it). Sorting and testing the whole vocabulary there made sampled tool calls ~7x slower: after a key only
        //  ':' is allowed, so the head never holds top_k allowed tokens.)
        if (!c.empty() && (logits[c[0]] - logits[heap_[head - 1]]) / p_.temperature > 20.0f) break;
        idx_.resize(V);
        for (int i = head; i < V; ++i) idx_[i] = i;
        for (const auto& [at, t] : out_) idx_[at] = t;
        std::sort(idx_.begin() + head, idx_.end(), gt);
      }
      const int t = r < head ? heap_[r] : idx_[r];
      // (no top-k: down to 40 temperatures below the first allowed, as sample(); the rest is sorted lower still)
      if (p_.top_k < 0 && !c.empty() && (logits[c[0]] - logits[t]) / p_.temperature > 40.0f) break;
      if (bans_ && logits[t] <= kBanned) continue;
      if (ok(t)) c.push_back(t);
    }
    if (c.empty()) return -1;
    if (p_.temperature <= 0.0f || c.size() == 1) return c[0];
    const float mx = logits[c[0]];
    std::vector<double> pr(c.size());
    double z = 0;
    for (size_t i = 0; i < c.size(); ++i) z += pr[i] = std::exp((logits[c[i]] - mx) / p_.temperature);
    size_t n = c.size();
    double cum = 0;
    for (size_t i = 0; i < c.size(); ++i) {
      pr[i] /= z;
      if (p_.min_p > 0 && pr[i] < p_.min_p * pr[0]) { n = std::max<size_t>(1, i); break; }
      cum += pr[i];
      if (cum >= p_.top_p) { n = i + 1; break; }
    }
    double tot = 0;
    for (size_t i = 0; i < n; ++i) tot += pr[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng_);
    for (size_t i = 0; i < n; ++i) {
      r -= pr[i];
      if (r <= 0) return c[i];
    }
    return c[n - 1];
  }
  // The logits after the logit bias, the frequency / repeat / presence penalties and the bans (the input itself when
  // none is set)
  const std::vector<float>& adjusted(const std::vector<float>& logits, const std::vector<int>& recent) {
    const bool fp = p_.frequency_penalty != 0.0f, rp = p_.repeat_penalty != 1.0f && p_.repeat_penalty > 0.0f &&
                                                       p_.repeat_last_n != 0;
    const bool pp = p_.presence_penalty != 0.0f;
    if (!fp && !rp && !pp && p_.logit_bias.empty()) return logits;
    adj_ = logits;
    const int V = (int)adj_.size();
    for (const auto& [t, b] : p_.logit_bias)
      if (t >= 0 && t < V && b > -100.0f) adj_[t] += b;
    if (fp) {
      std::unordered_map<int, int> cnt;
      for (int t : recent) ++cnt[t];
      for (const auto& [t, n] : cnt)
        if (t >= 0 && t < V) adj_[t] -= p_.frequency_penalty * (float)n;
    }
    if (rp) {
      const size_t n = p_.repeat_last_n < 0 ? recent.size() : std::min(recent.size(), (size_t)p_.repeat_last_n);
      std::unordered_set<int> seen(recent.end() - n, recent.end());
      for (int t : seen)
        if (t >= 0 && t < V) adj_[t] = adj_[t] > 0.0f ? adj_[t] / p_.repeat_penalty : adj_[t] * p_.repeat_penalty;
    }
    if (pp) {  // once per token in the text frequency_penalty counts (here, so that greedy decoding has it too)
      std::unordered_set<int> seen(recent.begin(), recent.end());
      for (int t : seen)
        if (t >= 0 && t < V && !(pp_exempt_ && (size_t)t < pp_exempt_->size() && (*pp_exempt_)[(size_t)t]))
          adj_[t] -= p_.presence_penalty;
    }
    for (const auto& [t, b] : p_.logit_bias)  // (last: no penalty lifts a banned token)
      if (t >= 0 && t < V && b <= -100.0f) adj_[t] = kBanned;
    return adj_;
  }

 private:
  // MSVC's partial_sort step for a token at `t` that beats the heap's top (_Pop_heap_hole_unchecked): the hole at
  // the top moves down to the larger child down to a leaf, then t moves up from there to where it belongs
  template <class Gt>
  void replace_top(int t, const Gt& gt) {
    const int bottom = (int)heap_.size(), last_parent = (bottom - 1) >> 1;
    int hole = 0, i = 0;
    while (i < last_parent) {
      i = 2 * i + 2;
      if (gt(heap_[i], heap_[i - 1])) --i;
      heap_[hole] = heap_[i];
      hole = i;
    }
    if (i == last_parent && bottom % 2 == 0) {
      heap_[hole] = heap_[bottom - 1];
      hole = bottom - 1;
    }
    for (int p = (hole - 1) >> 1; 0 < hole && gt(heap_[p], t); p = (hole - 1) >> 1) {
      heap_[hole] = heap_[p];
      hole = p;
    }
    heap_[hole] = t;
  }
  SamplingParams p_;
  std::mt19937_64 rng_;
  bool bans_ = false;
  const std::vector<uint8_t>* pp_exempt_ = nullptr;  // (set_presence_penalty)
  std::vector<float> adj_;
  std::vector<std::pair<int, float>> sp_t_, sp_m_;  // sample_sparse: the touched tokens adjusted; the merged row
  const char* sp_why_ = "";
  bool why(const char* w) {
    sp_why_ = w;
    return false;
  }
  std::vector<int> heap_, idx_;               // sample_allowed: the most likely tokens; the rest, when needed
  std::vector<std::pair<int, int>> out_;      // (position, token) of each top the heap replaced
};
