
// A small Mellum 2.1 ("mellum") GGUF with the real tensor names, quantization layout, and the
// feature that matters for the current bug: padded expert FFN (n_ff_exp=896 -> padded_k=1024,
// so Fp != F and mh_/mhq_/mhsc_/mh2_ are exercised). Small enough to run ref_forward on a
// laptop; faithful enough to reproduce the bugs that the real model exercises.
//
// usage: make_tiny_mellum OUT.gguf [--seed N]
//
// Deliberately faithful to the real Mellum2.1-12B-A2.5B-Instruct-Q4_K_M.gguf for:
//   - general.architecture = "mellum"
//   - rope.freq_base = 8192000.0 (what engine_mellum.h currently hardcodes;
//     the real GGUF's 500000 + YaRN is a *separate* bug we come to later)
//   - head_dim = 128, n_rot = 128 (matching the real model; exercises the "all lanes
//     participate in RoPE" path in attn_prep, not the head_dim=256 / n_rot=64 path)
//   - n_ff_exp = 896 (so padded_k(896) = 1024 and Fp != F, matching the real model)
//   - sliding_window_pattern per layer, sliding_window > 0
//   - no shared expert, no attn_gate, no DeltaNet, no MTP
// Smaller than the real model for speed:
//   - n_layer = 2, n_embd = 256, n_head = 8, n_head_kv = 2, n_expert = 4, n_expert_used = 2
//   - vocab = 512, sliding_window = 16 (window 16 with 2 layers; pattern {0, 1} tests both
//     the full-attention and sliding-window paths)
#include "../src/log.h"       // zlog, first (build.ps1 force-includes; g++ needs it)
#include "../zero/gguf_pack.h"  // zpack::Writer / put_kv
#include "../src/quants.h"    // f32_to_fp16
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace {

const std::string ARCH = "mellum";
int E = 256, NL = 2, NH = 8, NKV = 2, HD = 128, NROT = 128;
int NE = 4, NU = 2, FF = 896;
int SWA = 16;
int VOCAB = 512;

// ---- random numbers: xoshiro256** seeded through splitmix64; normals by Box-Muller
struct Rng {
  uint64_t s[4];
  bool have = false;
  double spare = 0;
  explicit Rng(uint64_t seed) {
    for (auto& x : s) {
      seed += 0x9E3779B97F4A7C15ull;
      uint64_t z = seed;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      x = z ^ (z >> 31);
    }
  }
  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  uint64_t next() {
    const uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return r;
  }
  double uniform() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
  double normal() {
    if (have) { have = false; return spare; }
    double u1;
    do u1 = uniform(); while (u1 <= 0);
    const double u2 = uniform(), r = std::sqrt(-2.0 * std::log(u1)), a = 6.283185307179586 * u2;
    spare = r * std::sin(a);
    have = true;
    return r * std::cos(a);
  }
};

typedef std::vector<float> F;

uint16_t f2bf(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

template <typename T> void put(std::vector<uint8_t>& o, T v) {
  const size_t n = o.size();
  o.resize(n + sizeof v);
  memcpy(&o[n], &v, sizeof v);
}

std::vector<uint8_t> encode(const F& x, uint32_t type) {
  std::vector<uint8_t> o;
  const size_t nb = x.size() / 32;
  switch (type) {
    case GGML_F32:
      o.resize(x.size() * 4);
      memcpy(o.data(), x.data(), o.size());
      return o;
    case GGML_F16:
      for (float v : x) put<uint16_t>(o, f32_to_fp16(v));
      return o;
    case GGML_BF16:
      for (float v : x) put<uint16_t>(o, f2bf(v));
      return o;
    default: break;
  }
  if (x.size() % 32) throw std::runtime_error("a block type needs a multiple of 32 values");
  o.reserve(nb * 34);
  for (size_t b = 0; b < nb; ++b) {
    const float* v = &x[b * 32];
    if (type == GGML_Q8_0) {
      float amax = 0;
      for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
      const uint16_t dh = f32_to_fp16(amax / 127.0f);
      const float df = fp16_to_f32(dh), inv = df > 0 ? 1.0f / df : 0.0f;
      put<uint16_t>(o, dh);
      for (int i = 0; i < 32; ++i)
        put<int8_t>(o, (int8_t)std::max(-127.0f, std::min(127.0f, std::nearbyint(v[i] * inv))));
    } else {
      throw std::runtime_error("encode: type " + std::to_string(type));
    }
  }
  return o;
}

uint64_t type_bytes(uint64_t n, uint32_t t) {
  switch (t) {
    case GGML_F32: return 4 * n;
    case GGML_F16: case GGML_BF16: return 2 * n;
    case GGML_Q8_0: return n / 32 * 34;
    case GGML_Q4_0: return n / 32 * 18;
  }
  throw std::runtime_error("type_bytes: type " + std::to_string(t));
}

struct Kv { std::string key; uint32_t t, et; GgufValue v; };
struct Tensor {
  std::string name;
  std::vector<uint64_t> dims;  // ne0 first (contiguous)
  uint32_t type;
  uint64_t nbytes;
  std::vector<uint8_t> data;
};

struct Model {
  std::vector<Kv> kv;
  std::vector<Tensor> ts;
  void u32(const std::string& k, int64_t v) { kv.push_back({k, 4, 0, v}); }
  void i32(const std::string& k, int64_t v) { kv.push_back({k, 5, 0, v}); }
  void f32(const std::string& k, double v) { kv.push_back({k, 6, 0, v}); }
  void b(const std::string& k, bool v) { kv.push_back({k, 7, 0, v}); }
  void str(const std::string& k, const std::string& v) { kv.push_back({k, 8, 0, v}); }
  void arr(const std::string& k, uint32_t et, const GgufValue& v) { kv.push_back({k, 9, et, v}); }
  // (shape outermost first, as numpy; dims stored ne0-first = reverse)
  void tensor(const std::string& name, const F& data, uint32_t type, std::vector<uint64_t> shape) {
    Tensor t;
    t.name = name;
    t.dims.assign(shape.rbegin(), shape.rend());
    t.type = type;
    t.data = encode(data, type);
    t.nbytes = t.data.size();
    ts.push_back(std::move(t));
  }
  void write(const std::string& path) {
    zpack::Writer w(path);
    w.put(std::string("GGUF").data(), 4);
    w.put<uint32_t>(3);
    w.put<uint64_t>(ts.size());
    w.put<uint64_t>(kv.size());
    for (auto& k : kv) zpack::put_kv(w, k.key, k.t, k.et, k.v);
    uint64_t off = 0;
    for (auto& t : ts) {
      w.str(t.name);
      w.put<uint32_t>((uint32_t)t.dims.size());
      for (uint64_t d : t.dims) w.put<uint64_t>(d);
      w.put<uint32_t>(t.type);
      w.put<uint64_t>(off);
      off = (off + t.nbytes + 31) / 32 * 32;
    }
    w.pad(32);
    for (auto& t : ts) {
      w.put(t.data.data(), t.data.size());
      w.pad(32);
    }
    w.close();
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
    printf("usage: make_tiny_mellum OUT.gguf [--seed N]\n");
    return argc < 2 ? 1 : 0;
  }
  const std::string out = argv[1];
  uint64_t seed = 41;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    else { fprintf(stderr, "make_tiny_mellum: unknown option %s\n", a.c_str()); return 2; }
  }
  try {
    Rng rng(seed);
    Model w;
    const std::string p = ARCH + ".";

    w.str("general.architecture", ARCH);
    w.str("general.name", "Mellum 2.1 tiny (random weights, inferzero test)");
    w.u32("general.alignment", 32);
    w.u32(p + "block_count", NL);
    w.u32(p + "context_length", 4096);
    w.u32(p + "embedding_length", E);
    w.u32(p + "attention.head_count", NH);
    w.u32(p + "attention.head_count_kv", NKV);
    w.u32(p + "attention.key_length", HD);
    w.u32(p + "attention.value_length", HD);
    w.u32(p + "rope.dimension_count", NROT);
    // (the value engine_mellum.h hardcodes today. The real GGUF has 500000 with
    //  YaRN factor 16, which is a *separate* bug. Matching 8192000 isolates the
    //  256->128 head-dim bug we are hunting.)
    w.f32(p + "rope.freq_base", 8192000.0);
    w.f32(p + "rope.scaling.factor", 16.0);
    w.str(p + "rope.scaling.type", "yarn");
    w.f32(p + "attention.layer_norm_rms_epsilon", 1e-5);
    w.u32(p + "attention.sliding_window", SWA);
    // (2 layers: pattern {0, 1} tests the full-attention and sliding-window paths)
    w.arr(p + "attention.sliding_window_pattern", 5, std::vector<int64_t>{0, 1});
    w.u32(p + "expert_count", NE);
    w.u32(p + "expert_used_count", NU);
    w.u32(p + "expert_feed_forward_length", FF);
    w.f32(p + "final_logit_softcapping", 0.0);  // (no softcap)
    w.u32(p + "vocab_size", VOCAB);

    // tokenizer: ids fed directly, tokens are placeholders
    std::vector<std::string> toks = {"<bos>", "<eos>", "<pad>"};
    std::vector<int64_t> ttype = {3, 3, 3};
    for (int i = 3; i < VOCAB; ++i) { toks.push_back("t" + std::to_string(i)); ttype.push_back(1); }
    w.str("tokenizer.ggml.model", "gpt2");
    w.arr("tokenizer.ggml.tokens", 8, toks);
    w.arr("tokenizer.ggml.token_type", 5, ttype);
    w.arr("tokenizer.ggml.merges", 8, std::vector<std::string>{});
    w.str("tokenizer.ggml.pre", "default");  // (suppresses "missing pre-tokenizer" warning)
    w.u32("tokenizer.ggml.bos_token_id", 0);
    w.u32("tokenizer.ggml.eos_token_id", 1);
    w.u32("tokenizer.ggml.padding_token_id", 2);
    w.b("tokenizer.ggml.add_bos_token", false);  // (raw ids: no auto-BOS prepended)
    w.b("tokenizer.ggml.add_eos_token", false);

    auto mat = [&](int n_out, int n_in, double scale = 1.0) {
      F v((size_t)n_out * n_in);
      const double s = scale / std::sqrt((double)n_in);
      for (auto& x : v) x = (float)(rng.normal() * s);
      return v;
    };
    auto normw = [&](int n) {
      F v(n);
      for (auto& x : v) x = (float)(1.0 + 0.1 * rng.normal());
      return v;
    };
    auto randn = [&](size_t n, double scale = 1.0) {
      F v(n);
      for (auto& x : v) x = (float)(scale * rng.normal());
      return v;
    };
    typedef std::vector<uint64_t> S;
    const uint32_t Q8 = GGML_Q8_0, F32 = GGML_F32, F16 = GGML_F16;

    w.tensor("token_embd.weight", randn((size_t)VOCAB * E, 0.02), F16, S{(uint64_t)VOCAB, (uint64_t)E});
    w.tensor("output_norm.weight", normw(E), F32, S{(uint64_t)E});
    w.tensor("output.weight", mat(VOCAB, E, 1.5), Q8, S{(uint64_t)VOCAB, (uint64_t)E});

    const int QN = NH * HD, KN = NKV * HD, ON = E;
    for (int il = 0; il < NL; ++il) {
      const std::string b = "blk." + std::to_string(il) + ".";
      w.tensor(b + "attn_norm.weight", normw(E), F32, S{(uint64_t)E});
      w.tensor(b + "attn_q.weight", mat(QN, E, 1.0), Q8, S{(uint64_t)QN, (uint64_t)E});
      w.tensor(b + "attn_k.weight", mat(KN, E, 1.0), Q8, S{(uint64_t)KN, (uint64_t)E});
      w.tensor(b + "attn_v.weight", mat(KN, E, 1.0), Q8, S{(uint64_t)KN, (uint64_t)E});
      w.tensor(b + "attn_q_norm.weight", normw(HD), F32, S{(uint64_t)HD});
      w.tensor(b + "attn_k_norm.weight", normw(HD), F32, S{(uint64_t)HD});
      w.tensor(b + "attn_output.weight", mat(ON, QN, 1.0), Q8, S{(uint64_t)ON, (uint64_t)QN});
      w.tensor(b + "ffn_norm.weight", normw(E), F32, S{(uint64_t)E});
      // (router: f32, as load_moe dequantizes it. NE rows of E. No shexp row: n_ff_shexp=0.)
      w.tensor(b + "ffn_gate_inp.weight", mat(NE, E, 4.0), F32, S{(uint64_t)NE, (uint64_t)E});
      // 3D experts: [NE][FF][E] gate/up, [NE][E][FF] down. The GGUF dims are ne0-first: {E, FF, NE}.
      // The 3D data is laid out expert-major: expert e's [FF][E] block first for gate/up, [E][FF] for down.
      // (encode takes a flat F; the layout is what load_moe / expert_mv expect: for expert e,
      //  row n of the [N][K] matrix is at offset ((e*N)+n)*K in the flat array. So we generate
      //  per expert, row by row.)
      {
        // gate: [NE][FF][E] -> flat row (e, n) of length E
        F gate((size_t)NE * FF * E);
        for (int e = 0; e < NE; ++e)
          for (int n = 0; n < FF; ++n)
            for (int k = 0; k < E; ++k)
              gate[((size_t)e * FF + n) * E + k] = (float)(rng.normal() * 3.0 / std::sqrt((double)E));
        w.tensor(b + "ffn_gate_exps.weight", gate, Q8, S{(uint64_t)NE, (uint64_t)FF, (uint64_t)E});
      }
      {
        F up((size_t)NE * FF * E);
        for (int e = 0; e < NE; ++e)
          for (int n = 0; n < FF; ++n)
            for (int k = 0; k < E; ++k)
              up[((size_t)e * FF + n) * E + k] = (float)(rng.normal() * 3.0 / std::sqrt((double)E));
        w.tensor(b + "ffn_up_exps.weight", up, Q8, S{(uint64_t)NE, (uint64_t)FF, (uint64_t)E});
      }
      {
        F dn((size_t)NE * E * FF);
        for (int e = 0; e < NE; ++e)
          for (int n = 0; n < E; ++n)
            for (int k = 0; k < FF; ++k)
              dn[((size_t)e * E + n) * FF + k] = (float)(rng.normal() * 1.0 / std::sqrt((double)FF));
        w.tensor(b + "ffn_down_exps.weight", dn, Q8, S{(uint64_t)NE, (uint64_t)E, (uint64_t)FF});
      }
    }
    w.write(out);
    printf("%s: %zu tensors, %zu keys (Fp=padded_k(%d)=1024, NE=%d, NU=%d, HD=%d, NROT=%d, SWA=%d)\n",
           out.c_str(), w.ts.size(), w.kv.size(), FF, NE, NU, HD, NROT, SWA);
  } catch (const std::exception& e) {
    fprintf(stderr, "make_tiny_mellum: %s\n", e.what());
    return 1;
  }
  return 0;
}
