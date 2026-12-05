// The attention strategy's plain part (the prompt-attention tuning plan's step A, 2026-12-05): which kernel a Qwen
// model's attention runs, and with what values, from the GPU kind's entry (zero/gemm/kind_defaults.h KindAttn) and the
// switches. The Engine's part (zero/gemm/strategies/attn.h) builds the plan once an engine, and the route functions
// (engine_qwen.h layer_attn / qsa_attention / qsa_float_attention, engine.h attn_decode_rows, the XMX forms' set-up in
// zero/xe2/engine_xe2.h) only read it. A plain header without the runtime, so tests/test_attn_plan.cpp checks it
// against the expressions it replaced on any PC. Today's values on every kind, so the same kernels, options and
// launches as before, bit for bit. Gemma 4's own attention (engine_gemma.h) and Inkling's (ink_attn) do not read it.
//
// ARC_ATTN_PLAN="route,key=value,...": the plan's values by hand, for sweeps (bench) and owners' tests. Every part is
// optional; a key set here wins over the older switches below. Route (prompt chunks of a plain causal int8 attention):
//   q8   attn_q8 on DP4a (as ARC_ATTN_FX=0 ARC_ATTN_XMX=0)
//   q8x  attn_q8 on XMX, its int8 dot products as DPAS (ARC_ATTN_FX=0 ARC_ATTN_XMX=1; 16-lane XMX only)
//   fx   attn_fx, flash attention on XMX (ARC_ATTN_FX=1; 16-lane XMX only; not bit-identical to attn_q8: KL)
//   ps   attn_ps, the head dims split over sub-groups (needs pns, phg, ptt, ptpw; bit-identical to attn_q8)
//   auto the GPU kind's choice (the same as no route)
// Keys: hs, tpw (attn_q8's q heads a sub-group and tokens a work-group), k4 (attn_q8 on DP4a: K's tile read as uint4,
// 0 / 1, bit-identical; 4 q heads a sub-group or more; the Qwen routes, not Gemma's); pns, phg, ptt, ptpw, from (attn_ps); nt, nh,
// pf, pfd, grf, qre (attn_fx); gq (attn_fa's q heads a sub-group); dsg, dsmax, dgrf, kw8 (the decode split's target
// sub-groups, keys a split at most, register file 128 / 256, 8-word K reads); ds, dslen, dsfrom (attn_dsplit: -1 the
// rules / 0 never / 1 every Qwen model, its keys a split, the position it starts at for fewer than 8 q heads a kv head).
// A value the kernels cannot take is left out with a note. The older switches are its aliases and keep working, with a
// one-line note: ARC_QWEN_PS="pns,phg,ptt,tpw[,from]" (ps keys), ARC_ATTN_FX_WG="NT,NH" (nt, nh), ARC_ATTN_FA_GQ=n (gq)
#pragma once
#include "kind_defaults.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace gemm {

// The attention routes (the catalog's Attn* routes, zero/gemm/catalog.h)
enum class AttnRoute : int {
  Q8,   // attn_q8 (ops_attn.cl, DP4a); with Flash Next / Qwen4's sparse masks attn_q8 -DQSA
  Q8x,  // attn_q8 built from attn_x.cl in front: its int8 dot products as DPAS, bit-identical to attn_q8
  Ps,   // attn_ps: the head dims split over sub-groups, bit-identical to attn_q8
  Fx,   // attn_fx (attn_fx.cl): flash attention on XMX, 8 tokens a sub-group
  Fa,   // attn_fa: the float attention (Qwen4 / Flash Next's precise mode, -DFA_QSA)
  Dec   // up to 8 rows: attn_decode / attn_split / attn_dsplit + attn_combine (QSA: attn_decode -DQSA)
};
inline const char* attn_route_name(AttnRoute r) {
  switch (r) {
    case AttnRoute::Q8: return "attn_q8";
    case AttnRoute::Q8x: return "attn_q8x";
    case AttnRoute::Ps: return "attn_ps";
    case AttnRoute::Fx: return "attn_fx";
    case AttnRoute::Fa: return "attn_fa";
    case AttnRoute::Dec: return "attn_dec";
    default: return "?";
  }
}

// The switches the plan reads, as the engine read them before (unset: the values below)
struct AttnEnv {
  std::string plan;           // ARC_ATTN_PLAN
  bool qwen_ps_set = false;   // ARC_QWEN_PS (an alias of the ps keys)
  std::string qwen_ps;
  bool fx_wg_set = false;     // ARC_ATTN_FX_WG (an alias of nt, nh)
  std::string fx_wg;
  bool fa_gq_set = false;     // ARC_ATTN_FA_GQ (an alias of gq; used when > 0)
  int fa_gq = 0;
  int fx = -1;                // ARC_ATTN_FX: -1 unset, else its value (0 off; 1, 2 on)
  int xmx = -1;               // ARC_ATTN_XMX: -1 unset, 0 off, 1 on
  bool fx_pf = true;          // ARC_ATTN_FX_PF=0: no L1 prefetch
  int fx_pfd = 0;             // ARC_ATTN_FX_PFD (0 unset)
  bool fx_grf_set = false;    // ARC_ATTN_FX_GRF ("128": the default register file)
  std::string fx_grf;
  int fx_qre = -1;            // ARC_ATTN_FX_QRE: -1 unset, 0, 1
  bool dec_grf128 = false;    // ARC_ATTN_DEC_GRF=128
  bool dec_sg_set = false;    // ARC_ATTN_DEC_SG
  int dec_sg = 0;
  bool dec_smax_set = false;  // ARC_ATTN_DEC_SMAX
  int dec_smax = 0;
  bool dec_kw8 = false;       // ARC_ATTN_DEC_KW8=1
  int ds = -1;                // ARC_QWEN_DSPLIT: -1 unset, else its value (1: every Qwen model; any other: never)
  bool ds_from_set = false;   // ARC_QWEN_DSPLIT_FROM
  int ds_from = 0;
  bool ds_len_set = false;    // ARC_QWEN_DS_S
  int ds_len = 0;
};
inline AttnEnv attn_env_read() {
  AttnEnv e;
  auto s = [](const char* n) { return getenv(n); };
  if (const char* v = s("ARC_ATTN_PLAN")) e.plan = v;
  if (const char* v = s("ARC_QWEN_PS")) e.qwen_ps_set = true, e.qwen_ps = v;
  if (const char* v = s("ARC_ATTN_FX_WG")) e.fx_wg_set = true, e.fx_wg = v;
  if (const char* v = s("ARC_ATTN_FA_GQ")) e.fa_gq_set = true, e.fa_gq = atoi(v);
  if (const char* v = s("ARC_ATTN_FX")) e.fx = atoi(v);
  if (const char* v = s("ARC_ATTN_XMX")) e.xmx = atoi(v) != 0 ? 1 : 0;
  if (const char* v = s("ARC_ATTN_FX_PF")) e.fx_pf = atoi(v) != 0;
  if (const char* v = s("ARC_ATTN_FX_PFD")) e.fx_pfd = std::clamp(atoi(v), 1, 4);
  if (const char* v = s("ARC_ATTN_FX_GRF")) e.fx_grf_set = true, e.fx_grf = v;
  if (const char* v = s("ARC_ATTN_FX_QRE")) e.fx_qre = atoi(v) != 0 ? 1 : 0;
  if (const char* v = s("ARC_ATTN_DEC_GRF")) e.dec_grf128 = std::string(v) == "128";
  if (const char* v = s("ARC_ATTN_DEC_SG")) e.dec_sg_set = true, e.dec_sg = atoi(v);
  if (const char* v = s("ARC_ATTN_DEC_SMAX")) e.dec_smax_set = true, e.dec_smax = atoi(v);
  if (const char* v = s("ARC_ATTN_DEC_KW8")) e.dec_kw8 = atoi(v) != 0;
  if (const char* v = s("ARC_QWEN_DSPLIT")) e.ds = atoi(v);
  if (const char* v = s("ARC_QWEN_DSPLIT_FROM")) e.ds_from_set = true, e.ds_from = atoi(v);
  if (const char* v = s("ARC_QWEN_DS_S")) e.ds_len_set = true, e.ds_len = atoi(v);
  return e;
}

// What the plan depends on: the GPU and the model's attention shape
struct AttnIn {
  Kind kind = Kind::XeLPG;
  bool dpas = false;        // the driver offers DPAS (ClRt::xmx)
  bool integrated = false;  // an iGPU
  int hpg = 1;              // q heads a kv head
  int hd = 256;             // the head's dims (attn_ps: 256 only)
  int fx_hd = 256;          // attn_fx's head dims (hp.qwen3 ? head_dim : 256, as attnfx_defs)
  bool gemma = false;       // Gemma 4 (attn_ps off; the plan's hs is not read for Gemma, attn_hs keeps its rule)
};

// The plan: one an engine, read by the route functions. The XMX forms' defaults need the start-up checks' result on an
// iGPU (Engine::xmx_), which comes after the plan: fx / q8x say "the kind's default" (-1) and the engine resolves it
struct AttnPlan {
  AttnRoute route = AttnRoute::Q8;  // ARC_ATTN_PLAN's route for plain prompt chunks: Q8 / Q8x / Fx / Ps forced, or
  bool route_set = false;           // not set (the kind's choice)
  // attn_q8 / attn_q8x (and the QSA prompt form): q heads a sub-group, sub-groups a token, tokens a work-group;
  // a work-group is 16 x nsp x tpw work-items (512 by default)
  int hs = 1, nsp = 1, tpw = 32;
  // attn_q8 on DP4a (the Qwen routes, the QSA form included): K's SLM tile read as uint4 (-DQ8_K4, bit for bit)
  bool k4 = false;
  // attn_q8 in 32-lane sub-groups, 32-key tiles (attn_q8w, -DQ8_S32; Xe3's iGPUs): the plain prompt chunks' DP4a route
  // only (not the QSA form, not XMX), at tpw / 2 tokens a work-group, the same work-items. Not bit for bit with attn_q8
  // (the softmax goes by 32 keys): opt-in, KL-checked
  bool s32 = false;
  int tpw_s32() const { return tpw / 2 > 0 ? tpw / 2 : 1; }
  // attn_ps for chunks ending past ps_from; pns 0: never
  int ps_pns = 0, ps_phg = 0, ps_ptt = 0, ps_tpw = 0, ps_from = 0;
  // attn_fx: -1 the kind's default (fx_kind, an iGPU only where XMX passed its checks), 0 off, 1 on
  int fx = -1;
  bool fx_kind = false;
  int fx_nt = 16, fx_nh = 2, fx_pfd = 1;  // token groups of 8 and q heads a work-group; the prefetch's distance
  bool fx_pf = true, fx_grf128 = false, fx_qre = false;
  // attn_q8 on XMX (attn_x.cl): -1 the kind's default (q8x_kind, as fx), 0 off, 1 on
  int q8x = -1;
  bool q8x_kind = false;
  int fa_gq = 1;  // attn_fa: q heads a sub-group
  // up to 8 rows (attn_decode_rows): the key split's target sub-groups and longest split, the register file, 8-word K
  // reads; attn_dsplit: ds (-1 the rules, 0 never, 1 every Qwen model in the 2-head form), from ds_hpg q heads a kv
  // head, its keys a split, and below ds_hpg from position ds_from (-1 never)
  int dec_sg = 512, dec_smax = 256;
  bool dec_grf128 = false, dec_kw8 = false;
  int ds = -1, ds_hpg = 8, ds_len = 256, ds_from = -1;
};

// (the q heads a sub-group of attn_decode and the QSA decode: the largest of 3, 2, 1 dividing hpg with a power-of-two
//  quotient <= 32; attn_q8 takes 4 where that divides as well, attn_hs_q8)
inline int attn_hs_for(int hpg) {
  for (int h : {3, 2, 1})
    if (hpg % h == 0 && ((hpg / h) & (hpg / h - 1)) == 0 && hpg / h <= 32) return h;
  return 1;
}
// attn_q8's (Qwen): 4 q heads a sub-group where the GQA ratio allows, despite a few spilled registers (16K prompt,
// bench/attn_bench: 8 q heads a kv head (the 35B) 544 -> 479 ms a layer, 4 (the 9B) 531 -> 468; 6 (the 27B) stays at 3:
// 6 a sub-group spills, slower)
inline int attn_hs_q8(int hpg) {
  if (hpg % 4 == 0 && hpg / 4 <= 32 && ((hpg / 4) & (hpg / 4 - 1)) == 0) return 4;
  return attn_hs_for(hpg);
}
// the largest number of q heads <= cap that divides hpg (attn_fa's GQ)
inline int attn_gq_div(int hpg, int cap) {
  for (int g = std::min(hpg, cap); g > 1; --g)
    if (hpg % g == 0) return g;
  return 1;
}
inline bool attn_pow2(int v) { return v > 0 && (v & (v - 1)) == 0; }
// The most work-items a work-group of attn_q8 / attn_ps (built with the 256-register file) takes: a 256-register
// thread holds half an execution unit's slots, so 32 sub-groups of 16 (Xe-LPG refused attn_q8's 1,024, the 27B with
// tpw=32, 2026-12-05). The backstop of the plan; the built kernel's own limit is read before its first launch
// (zero/gemm/strategies/attn.h attn_q8_kernel / attn_ps_kernel)
inline constexpr int kAttnWg256 = 512;

// The plan for one engine. notes: what was set by hand and what was left out (said once by the engine)
inline AttnPlan plan_attention(const AttnIn& in, const AttnEnv& env, std::string* notes = nullptr) {
  const KindAttn& k = kind_entry(in.kind).attn;
  AttnPlan p;
  auto note = [&](const std::string& s) {
    if (notes) *notes += (notes->empty() ? "" : "; ") + s;
  };
  const int hpg = std::max(1, in.hpg);
  // ---- ARC_ATTN_PLAN's parts (applied after the defaults and the older switches below)
  struct Kv {
    bool set = false;
    int v = 0;
  };
  Kv hs, tpw, k4, s32, pns, phg, ptt, ptpw, from, nt, nh, pf, pfd, grf, qre, gq, dsg, dsmax, dgrf, kw8, ds, dslen, dsfrom;
  {
    const struct { const char* n; Kv* kv; } keys[] = {
        {"hs", &hs},   {"tpw", &tpw},   {"k4", &k4},     {"s32", &s32},   {"pns", &pns},   {"phg", &phg},   {"ptt", &ptt},     {"ptpw", &ptpw},
        {"from", &from}, {"nt", &nt},   {"nh", &nh},     {"pf", &pf},     {"pfd", &pfd},     {"grf", &grf},
        {"qre", &qre}, {"gq", &gq},     {"dsg", &dsg},   {"dsmax", &dsmax}, {"dgrf", &dgrf}, {"kw8", &kw8},
        {"ds", &ds},   {"dslen", &dslen}, {"dsfrom", &dsfrom}};
    size_t i = 0;
    const std::string& s = env.plan;
    while (i <= s.size() && !s.empty()) {
      size_t j = s.find(',', i);
      if (j == std::string::npos) j = s.size();
      std::string t = s.substr(i, j - i);
      while (!t.empty() && t.front() == ' ') t.erase(t.begin());
      while (!t.empty() && t.back() == ' ') t.pop_back();
      i = j + 1;
      if (t.empty()) continue;
      const size_t eq = t.find('=');
      if (eq == std::string::npos) {
        if (t == "q8") p.route = AttnRoute::Q8, p.route_set = true;
        else if (t == "q8x") p.route = AttnRoute::Q8x, p.route_set = true;
        else if (t == "fx") p.route = AttnRoute::Fx, p.route_set = true;
        else if (t == "ps") p.route = AttnRoute::Ps, p.route_set = true;
        else if (t == "fa") note("route fa left out: the float attention is the model's precision (Qwen4 / Flash Next precise), not a choice here");
        else if (t != "auto") note("route '" + t + "' not known (q8, q8x, fx, ps, auto)");
        continue;
      }
      const std::string key = t.substr(0, eq), val = t.substr(eq + 1);
      char* end = nullptr;
      const long v = strtol(val.c_str(), &end, 10);
      bool found = false;
      for (const auto& kk : keys)
        if (key == kk.n) {
          found = true;
          if (val.empty() || !end || *end) note(key + "=" + val + " left out: not a number");
          else kk.kv->set = true, kk.kv->v = (int)v;
        }
      if (!found) note("key '" + key + "' not known");
    }
  }

  // ---- attn_q8: hs, nsp, tpw
  p.hs = attn_hs_q8(hpg);
  if (hs.set) {
    if (hs.v >= 1 && hpg % hs.v == 0 && attn_pow2(hpg / hs.v) && hpg / hs.v <= 32) p.hs = hs.v;
    else note("hs=" + std::to_string(hs.v) + " left out: it must divide " + std::to_string(hpg) + " q heads into a power of two of sub-groups, at most 32");
  }
  p.nsp = hpg / p.hs;
  p.tpw = 32 / p.nsp;
  if (tpw.set) {
    const int lsz = 16 * p.nsp * tpw.v;
    if (tpw.v >= 1 && attn_pow2(lsz) && lsz <= kAttnWg256) p.tpw = tpw.v;
    else note("tpw=" + std::to_string(tpw.v) + " left out: 16 x " + std::to_string(p.nsp) + " sub-groups x tpw must be a power of two up to " + std::to_string(kAttnWg256) + " (the 256-register file)");
  }
  // (k4 from 4 q heads a sub-group: with 3 (the 27B) the K4 form spilled 416 bytes on the laptop's driver and 384 with
  //  ocloc 26.40 on arl-h / dg2, 2026-12-06)
  p.k4 = k4.set ? k4.v != 0 : k.q8_k4;
  if (p.k4 && p.hs < 4) {
    if (k4.set) note("k4=1 left out: " + std::to_string(p.hs) + " q heads a sub-group (the K4 form needs 4 or more)");
    p.k4 = false;
  }
  // (s32: SB 1 and whole 128-dim chunks (attn_q8w's q words a lane), and its work-group, 32 x nsp x tpw / 2, inside a
  //  key block's words, 4 x hd, so each work-item fetches whole blocks. The kinds with 64-byte registers only (Xe2,
  //  Xe3, a Max): on 32-byte ones (Xe-LP / Xe-LPG / Alchemist) ocloc 26.40 builds it as two 16-lane halves and spills
  //  1.9-5 KB; s32=2 builds it there anyway, for correctness tests on such a GPU)
  if (s32.set && s32.v) {
    const int lsz = 32 * p.nsp * p.tpw_s32();
    const bool grf64 = in.kind == Kind::Xe2LPG || in.kind == Kind::Xe3LPG || in.kind == Kind::Xe2HPG || in.kind == Kind::XeHPC;
    if (in.gemma) note("s32=1 left out: Gemma's attention keeps attn_q8");
    else if (!grf64 && s32.v != 2) note(std::string("s32=1 left out: GPU kind ") + kind_name(in.kind) + " has 32-byte registers (it spills there; s32=2 forces it, tests only)");
    else if (in.fx_hd % 128) note("s32=1 left out: " + std::to_string(in.fx_hd) + " head dims (a multiple of 128 needed)");
    else if (lsz > kAttnWg256 || (4 * in.fx_hd) % lsz)
      note("s32=1 left out: its work-group, 32 x " + std::to_string(p.nsp) + " x " + std::to_string(p.tpw_s32()) +
           ", must divide " + std::to_string(4 * in.fx_hd) + " and be at most " + std::to_string(kAttnWg256));
    else p.s32 = true;
  }

  // ---- attn_ps (Qwen, 256 dims): the kind's values, ARC_QWEN_PS, then the keys; checked as qwen_ps did
  if (!in.gemma && in.hd == 256) {
    p.ps_pns = k.ps_pns, p.ps_phg = k.ps_phg, p.ps_ptt = k.ps_ptt, p.ps_tpw = k.ps_tpw, p.ps_from = k.ps_from;
    bool given = false;
    if (env.qwen_ps_set) {
      int a[5] = {0, 0, 0, 0, 0};
      const int n = sscanf(env.qwen_ps.c_str(), "%d,%d,%d,%d,%d", &a[0], &a[1], &a[2], &a[3], &a[4]);
      p.ps_pns = a[0], p.ps_phg = a[1], p.ps_ptt = a[2], p.ps_tpw = a[3], p.ps_from = a[4];
      given = true;
      if (n < 4) p.ps_pns = 0;  // (all four fields given, else off: a missing or 0 phg / ptt divided by zero, BUGS.md 8)
    }
    if (pns.set) p.ps_pns = pns.v, given = true;
    if (phg.set) p.ps_phg = phg.v, given = true;
    if (ptt.set) p.ps_ptt = ptt.v, given = true;
    if (ptpw.set) p.ps_tpw = ptpw.v, given = true;
    if (from.set) p.ps_from = from.v, given = true;
    if (given && (p.ps_phg <= 0 || p.ps_ptt <= 0 || p.ps_tpw <= 0 || (p.ps_pns && (hpg % p.ps_phg || p.ps_tpw % p.ps_ptt)))) {
      if (p.ps_pns) note("attn_ps left out: pns, phg, ptt, ptpw must be positive, phg divide the q heads, ptt divide ptpw");
      p.ps_pns = 0;
    }
    // (its work-group: 16 x head groups x a sub-group's token rows x dim groups, as layer_attn launches it)
    if (given && p.ps_pns) {
      const long lsz = 16L * (hpg / p.ps_phg) * (p.ps_tpw / p.ps_ptt) * p.ps_pns;
      if (lsz > kAttnWg256) {
        note("attn_ps left out: its work-group " + std::to_string(lsz) + " is past " + std::to_string(kAttnWg256) + " (the 256-register file)");
        p.ps_pns = 0;
      }
    }
  } else if (pns.set || env.qwen_ps_set) {
    note("attn_ps left out: 256-dim Qwen heads only");
  }
  if (p.route_set && p.route == AttnRoute::Ps && !p.ps_pns) {
    note("route ps left out: it needs pns, phg, ptt, ptpw");
    p.route_set = false;
  }

  // ---- attn_fx: on by default where the kind has 16-lane XMX (an iGPU where XMX passed its checks: the engine)
  p.fx_kind = k.fx;
  p.fx = env.fx < 0 ? -1 : env.fx != 0 ? 1 : 0;
  // (32 sub-groups, every thread slot of an Xe-core with 256 registers; two q heads where the GQA ratio is even: a
  //  B70's 27B 16K prompt, attention 965 ms at 4 x 6, 772 at 5 x 6, 707 at 16 x 2, 710 at 32 x 1)
  {
    const int cap = std::max(1, k.fx_sgs);
    int fnh = hpg % k.fx_nh == 0 ? k.fx_nh : 1, fnt = cap / fnh;
    if (env.fx_wg_set) sscanf(env.fx_wg.c_str(), "%d,%d", &fnt, &fnh);
    if (nt.set) fnt = nt.v;
    if (nh.set) fnh = nh.v;
    if (fnh < 1 || hpg % fnh) fnh = hpg;
    while (fnh > 1 && fnt * fnh > cap) {  // (at most 32 sub-groups: the largest divisor of the GQA ratio that fits)
      int d = fnh - 1;
      while (hpg % d) --d;
      fnh = d;
    }
    if (fnt < 1 || fnt * fnh > cap) fnt = std::max(1, cap / fnh);
    p.fx_nt = fnt, p.fx_nh = fnh;
  }
  p.fx_pf = pf.set ? pf.v != 0 : env.fx_pf;
  p.fx_pfd = pfd.set ? std::clamp(pfd.v, 1, 4) : env.fx_pfd ? env.fx_pfd : k.fx_pfd;
  // (ARC_ATTN_FX_GRF=128: the default register file on any GPU; a Max's default since 2026-11-24, hibagus #48)
  p.fx_grf128 = grf.set ? grf.v == 128 : env.fx_grf_set ? env.fx_grf == "128" : k.fx_grf128;
  p.fx_qre = qre.set ? qre.v != 0 : env.fx_qre < 0 ? k.fx_qre : env.fx_qre == 1;

  // ---- attn_q8 on XMX: on by default where attn_fx is (16-lane XMX)
  p.q8x_kind = k.q8x;
  p.q8x = env.xmx;

  // ---- the route by hand: the XMX forms on or off
  if (p.route_set) {
    if (p.route == AttnRoute::Q8) p.fx = 0, p.q8x = 0;
    else if (p.route == AttnRoute::Q8x) p.fx = 0, p.q8x = 1;
    else if (p.route == AttnRoute::Fx) p.fx = 1;
  }

  // ---- attn_fa's q heads a sub-group: the kind's cap (2 on Xe-LPG without DPAS: spills at 4), or ARC_ATTN_FA_GQ / gq
  {
    int cap = in.dpas ? k.fa_gq : k.fa_gq_nodpas;
    if (env.fa_gq_set && env.fa_gq > 0) cap = env.fa_gq;
    if (gq.set) {
      if (gq.v > 0) cap = gq.v;
      else note("gq=" + std::to_string(gq.v) + " left out: at least 1");
    }
    p.fa_gq = attn_gq_div(hpg, cap);
  }

  // ---- up to 8 rows
  p.dec_sg = dsg.set ? std::clamp(dsg.v, 1, 512) : env.dec_sg_set ? std::clamp(env.dec_sg, 1, 512) : k.dec_sg;  // (at most 512: apart_ holds that many splits a row)
  p.dec_smax = dsmax.set ? (std::max(1, dsmax.v) + 15) / 16 * 16 : env.dec_smax_set ? (std::max(1, env.dec_smax) + 15) / 16 * 16 : k.dec_smax;
  p.dec_grf128 = dgrf.set ? dgrf.v == 128 : env.dec_grf128;
  p.dec_kw8 = kw8.set ? kw8.v != 0 : env.dec_kw8;
  p.ds = ds.set ? ds.v : env.ds;
  p.ds_hpg = k.ds_hpg;
  // (at least 256: apart_ holds ctx / 256 + 1 splits)
  p.ds_len = dslen.set ? (std::max(256, dslen.v) + 15) / 16 * 16 : env.ds_len_set ? (std::max(256, env.ds_len) + 15) / 16 * 16 : k.ds_len;
  // (the kind's start below ds_hpg q heads: discrete cards of the kinds that have one (Alchemist), ARC_QWEN_DSPLIT_FROM
  //  moving it there; dsfrom= sets it on any GPU)
  p.ds_from = k.ds_from >= 0 && !in.integrated ? (env.ds_from_set ? env.ds_from : k.ds_from) : -1;
  if (dsfrom.set) p.ds_from = dsfrom.v;
  if (p.ds_from < 0) p.ds_from = -1;
  return p;
}

// The prompt chunk's route of a plain causal int8 attention (not QSA, not float): attn_ps past its start, else the
// flash attention where it was built, else attn_q8 (its XMX form where that was built)
inline AttnRoute attn_prompt_route(const AttnPlan& p, int T, int pos, bool fx_built, bool q8x_built) {
  if (p.ps_pns && pos + T > p.ps_from) return AttnRoute::Ps;
  if (fx_built) return AttnRoute::Fx;
  return q8x_built ? AttnRoute::Q8x : AttnRoute::Q8;
}

// (the plan's values for ARC_GEMM_PLAN's line)
inline std::string attn_plan_text(const AttnPlan& p, AttnRoute r) {
  char b[200];
  switch (r) {
    case AttnRoute::Q8:
      if (p.s32)
        snprintf(b, sizeof b, "hs %d nsp %d tpw %d (work-group %d) s32 1", p.hs, p.nsp, p.tpw_s32(), 32 * p.nsp * p.tpw_s32());
      else
        snprintf(b, sizeof b, "hs %d nsp %d tpw %d (work-group %d) k4 %d", p.hs, p.nsp, p.tpw, 16 * p.nsp * p.tpw, p.k4 ? 1 : 0);
      break;
    case AttnRoute::Q8x:
      snprintf(b, sizeof b, "hs %d nsp %d tpw %d (work-group %d)", p.hs, p.nsp, p.tpw, 16 * p.nsp * p.tpw);
      break;
    case AttnRoute::Ps:
      snprintf(b, sizeof b, "pns %d phg %d ptt %d tpw %d from %d", p.ps_pns, p.ps_phg, p.ps_ptt, p.ps_tpw, p.ps_from);
      break;
    case AttnRoute::Fx:
      snprintf(b, sizeof b, "nt %d nh %d pf %d pfd %d grf %d qre %d", p.fx_nt, p.fx_nh, p.fx_pf ? 1 : 0, p.fx_pfd,
               p.fx_grf128 ? 128 : 256, p.fx_qre ? 1 : 0);
      break;
    case AttnRoute::Fa: snprintf(b, sizeof b, "gq %d", p.fa_gq); break;
    case AttnRoute::Dec:
      snprintf(b, sizeof b, "split sg %d smax %d grf %d kw8 %d | dsplit %s from %d q heads, len %d, else from position %d",
               p.dec_sg, p.dec_smax, p.dec_grf128 ? 128 : 256, p.dec_kw8 ? 1 : 0,
               p.ds < 0 ? "by the rules" : p.ds == 1 ? "every model" : "never", p.ds_hpg, p.ds_len, p.ds_from);
      break;
    default: return "-";
  }
  return b;
}

}  // namespace gemm
