// The shared GEMM layer's per-kind entries (Phase 2's second part, docs/design-qwen4.md section 2 item 1): what each
// GPU kind's dense GEMM and GEMV parameters are when no switch is set, and since item 3 its MoE experts' (the expert
// strategy, zero/gemm/strategies/expert.h). Before, each default was an expression of the
// GPU's traits in zero/xe2/engine_xe2.h (integrated or not, 8-lane sub-groups or not, a Max, the thread count); now the
// kind (zero/gemm/kind.h) names its entry, and the facts that still vary inside one kind are inputs:
//  - dpas: the driver offers DPAS (ClRt::xmx). The kind is the hardware; whether XMX is usable is a filter, not a kind;
//  - threads: the GPU's thread count (a Pro B60 / B65 1,280, a B70 2,048, both Xe2HPG);
//  - moe: a mixture-of-experts model (the one-token GEMV's reads ahead were measured apart for it).
// A switch set by hand still wins, as before (the engine's helpers read it first). A plain header without the runtime,
// so tests/test_gemm_params.cpp checks every kind against the expressions it replaces on any PC.
// The entries give today's values for the real hardware of each kind. Two cases where the traits and the kind differ
// change with it: ARC_NO_SG8=1 (a test switch: the 16-lane kernels on an 8-lane GPU) no longer gives an Alchemist card
// the B-series' GEMV rules and register file, and DG1 (Xe-LP, discrete, no DPAS) had none of them anyway.
#pragma once
#include "kind.h"

namespace gemm {

// A kind's attention defaults (the attention strategy, zero/gemm/attn_plan.h; moved from zero/xe2/engine_xe2.h,
// engine_setup.h and engine.h attn_decode_rows, 2026-12-05, today's values):
//  - fx, q8x: attn_fx and attn_q8 on XMX by default, on the kinds with 16-lane XMX (Lunar Lake, Panther Lake, the
//    B-series, a Max; an iGPU only where XMX passed its start-up checks). Before, the default was "a discrete card, or
//    an iGPU with 16-lane XMX"; the 8-lane kinds never took either (ARC_NO_SG8=1, a test switch, no longer gives an
//    Alchemist card these defaults: ARC_ATTN_PLAN=fx / q8x still does);
//  - fa_gq / fa_gq_nodpas: attn_fa's q heads a sub-group at most, with and without DPAS offered: 2 on Xe-LPG without
//    DPAS (Meteor Lake, Arrow Lake: at 4 the driver spilled Flash Next's precise forms 3.3-3.5 KB, 2026-12-02), else 4;
//    since 2026-12-08 2 on every kind with 32-byte registers, DPAS or not (the 140T, Alchemist) and 1 on Xe-LP (DG1):
//    ocloc 26.40 at 256 registers, plain / FA_QSA / FA_QSA_SPLIT, arl-h GQ 4 131 / 132 / 166 scratch messages, dg2-g10
//    125 / 128 / 161, GQ 2 0; dg1 GQ 2 71 / 78 / 124, GQ 1 0 (tof06's 140T, #127: 2,592 / 2,432 bytes at GQ 4)
//    fa_gq_linux: on Linux, where set (> 0), in place of fa_gq: 8 on the B-series (2026-12-07; Qwen4's precise mode at
//    32K, the logits unchanged: B580 +3.4 % twice, attention -22 %; B60s +6.7 / +7.4 %; B70 attention -14 / -17 %).
//    Windows keeps 4: a Windows B580 measured attention +34 % at gq 8 (docs/xe2-tuning.md)
//  - fx_sgs / fx_nh: attn_fx's sub-groups a work-group at most and its q heads a sub-group where they divide the GQA
//    ratio (32 x 2 heads: a B70's 27B 16K prompt, attention 707 ms against 965 at 4 x 6); fx_grf128: its default
//    register file (a Max since 2026-11-24, hibagus #48: the 262K prompt 428 -> 529 tok/s); fx_pfd: the L1 prefetch's
//    distance in spans; fx_qre: the query read again each span (off everywhere until a Windows B60 / B70 A B B A);
//  - ps_*: attn_ps's dim groups, q heads and tokens a sub-group, tokens a work-group, its start; pns 0: never;
//  - dec_sg / dec_smax: up to 8 rows' key split: the sub-groups it aims for and the longest split;
//  - ds_hpg / ds_len / ds_from: attn_dsplit from this many q heads a kv head (the 35B's 8: 64K 1.16 -> 0.94 ms a
//    layer), its keys a split, and below that from position ds_from on discrete cards of the kind (Alchemist 16,384:
//    skipzx-lab's A770 27B at 92K, attention 369.8 / 373.6 -> 307.9 ms, #45; DG1 kept it too, as before), -1 never
//  - q8_k4: attn_q8 on DP4a with K's SLM tile read as uint4 (the plan's k4, bit-identical; Qwen routes only, 4 q heads
//    a sub-group or more: with 3 the form spilled 416 bytes on the laptop): on for
//    Xe-LPG (Meteor Lake, the 35B at 32K: attention 15.6 -> 14.9 s, prompt +1.5 %, 2026-12-06), off elsewhere until a
//    card measures it (the SLM's banks differ by family)
//  - fa_vb: attn_fa reads a value row as two sub-group block reads and writes its output the same way (-DFA_VB, the
//    plan's vb, bit for bit; not in the QSA decode's key split): on for Xe-LPG (Meteor Lake, Qwen4 precise pp4096 A B B A:
//    attention 2,581 -> 1,889 ms, -27 %; 271.8 -> 287.2 tok/s, 2026-12-08), off elsewhere until a card measures it
struct KindAttn {
  bool fx, q8x;
  int fa_gq, fa_gq_nodpas;
  int fx_sgs, fx_nh;
  bool fx_grf128;
  int fx_pfd;
  bool fx_qre;
  int ps_pns, ps_phg, ps_ptt, ps_tpw, ps_from;
  int dec_sg, dec_smax;
  int ds_hpg, ds_len, ds_from;
  bool q8_k4;
  int fa_gq_linux = 0;
  bool fa_vb = false;
};
// (no 16-lane XMX: attn_q8 on DP4a; the discrete ones (DG1, Alchemist) with attn_dsplit from 16,384)
inline constexpr KindAttn kAttnDp4a{false, false, 2, 2, 32, 2, false, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, 16384, false};
// (Xe-LP, an iGPU or DG1: kAttnDp4a with attn_fa at 1 q head a sub-group)
inline constexpr KindAttn kAttnXeLP{false, false, 1, 1, 32, 2, false, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, 16384, false};
inline constexpr KindAttn kAttnXeLPG{false, false, 2, 2, 32, 2, false, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, -1, true, 0, true};
// (Arrow Lake H, the Arc 140T: Xe-LPG's values without k4, which no 140T has measured)
inline constexpr KindAttn kAttnXeLPGPlus{false, false, 2, 2, 32, 2, false, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, -1, false};
inline constexpr KindAttn kAttnXmx16{true, true, 4, 4, 32, 2, false, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, -1, false};
// (the B-series: the iGPUs' 16-lane XMX values, attn_fa's 8 q heads a sub-group on Linux)
inline constexpr KindAttn kAttnXe2HPG{true, true, 4, 4, 32, 2, false, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, -1, false, 8};
inline constexpr KindAttn kAttnXeHPC{true, true, 4, 4, 32, 2, true, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, -1, false};

struct KindEntry {
  Kind kind;
  bool discrete;  // a card (its own memory): the GEMV rules were measured on cards only
  bool lanes16;   // 16-lane sub-groups only, 64-byte registers: 128 registers hold the XMX GEMM (no spill), and the
                  // GEMV rules of the 16-lane cards apply
  int t1_by_type; // the one-token GEMV's rows by type, not by the thread count: 0 never, N at or below N threads
                  // unless ARC_GEMV_WAVE is set (the B60's die and the B65), -1 always (a Max: one row, ARC_GVROWS=1)
  // the W8 tile's defaults (gemm.cl / gemm_x8.cl): tokens a tile, 16-column groups a work-group, superblocks a split-K
  // piece, rows swept together, token tiles a work-group at most. The same on every kind today; the 140T preset's
  // forms (32 tokens, 2 column groups) are its own, where p140_take takes a GEMM
  int tile_tm, tile_cg, tile_split_sb, tile_rgroup, tile_wgy_max;
  // the experts' defaults (zero/gemm/strategies/expert.h; moved from engine_moe.h and zero/xe2/engine_xe2.h,
  // 2026-12-05): the per-tile kernels' rows a sub-group, gate / up and one token's down projection; moe_gemm's 16-column
  // groups a work-group; moe_gemm's tiles in 128 registers where DPAS is offered (else 256).
  //  - a Data Center GPU Max: 4 / 8 rows and CG 4, hibagus's one-stack Max 1550 sweeps (issue #48, 2026-11-20, main
  //    03c310a, the same logits as the defaults'): the 35B-A3B's generation ARC_MOE_GR_GU=4 + ARC_MOE_GR_DN=8 81.6 ->
  //    88.0 tok/s, its 4K prompt ARC_MOE_GRF=256 + ARC_MOE_CG=4 4,665 -> 5,138;
  //  - B-series, 128 registers since 2026-11-16: a Pro B70's 35B 8K prompt 5,377 / 5,338 -> 5,612 tok/s, +4.4-5.1 %
  //    (joshdev-de, issue #27, release 2026.11.16.12); the same source, another register file. iGPUs keep 256 (the 128
  //    build spilled there), Alchemist and the 140T too (32-byte registers), a Max 256 as measured above
  int moe_gr_gu, moe_gr_dn, moe_cg;
  bool moe_grf128;
  KindAttn attn;  // the attention's defaults (KindAttn above)
  // moe_rg for Q4_K / Q5_K experts too, with their mins (ARC_MOE_RG_KQ; zero/gemm/strategies/expert.h moe_rg_kq_on), the
  // default since 2026-12-08 on Xe-LPG (the laptop's 125H: Qwen4 precise pp4096 +23 %, A B B A) and Alchemist (an A770,
  // #125, 2026-12-07: 592.8 / 592.9 -> 771.7 / 763.4 tok/s, +29.5 %, one pair; an A B B A asked: if it disagrees, off
  // again); KL-checked, not bit for bit (docs/before-after.md 2026-12-08). Since 2026-12-08 also on the B-series (a B60,
  // #121, Linux, Qwen4 UD-IQ4_XS precise: 4K 805 tok/s with KQ, 841 + XMX, 912 + XMX + FOLD, 16K 706 / 733 / 786, A B B
  // A; a B580, #123: the experts' kernels at 4K 5,767 -> 2,964 ms) and Xe3-LPG (a B390, #126, Windows: 276 -> 460 tok/s,
  // +66 %, the experts 9,648 -> 3,696 ms, one order). The other kinds until their owners measure it
  bool moe_rg_kq = false;
  // moe_rg's tile slots a half-pass: 16 (whole) on every kind; 8 (decode_moe.cl -DRG_TH=8, ARC_MOE_RG_TH=8; bit for bit)
  // takes the tile in two halves, half the sums live, the weights decoded twice. On the 32-byte-register kinds the whole
  // tile's sums spill with ocloc 26.40 (256 registers, RG_TP 4: arl-h up to 28 scratch messages, dg2-g10 up to 92, mtl-h
  // up to 94; with halves 0 but mtl-h Q4_1, 10 -> 189), but the laptop's 125H, whose driver builds it without a spill,
  // took 205 / 215 -> 168 / 176 tok/s with halves (Qwen4 UD-IQ4_XS pp4096, A B B A, 2026-12-08): 8 here once a 140T or
  // an A770 measures it faster. Not Xe-LP: tgllp spills with both forms
  int moe_rg_th = 16;
  // moe_rg on XMX (ARC_MOE_RG_XMX, zero/xe2/engine_moe_xw.h; bit for bit, checked at each type's first use) and a
  // two-pass model's passes in one launch (ARC_MOE_RG_FOLD, zero/gemm/strategies/expert.h; bit for bit): on the B-series
  // since 2026-12-08 (the B60's numbers above: + XMX +4.5 % / +3.8 %, + FOLD a further +8.4 % / +7.2 % at 4K / 16K, both
  // IQ4_XS and Q4_K on XMX). The switch, 0 or 1, still wins. The default takes XMX only where moe_rg runs anyway (a
  // two-pass model's chunks, chunks under 1,152 tokens, down projections): moe_rg in place of decode + GEMM stays
  // ARC_MOE_RG_XMX=1's (a Pro B70's 35B was slower so, 2026-11-17). Off elsewhere until a card measures them (the
  // B390's owner has an A B B A to run)
  bool moe_rg_xmx = false, moe_rg_fold = false;
  // the HC mixers as int8 GEMMs in two passes (ARC_HC_W8, zero/engine_flashnext.h; KL-checked: Qwen4 precise 0.0038
  // prose / 0.0017 code against f32): on the B-series and Xe3-LPG since 2026-12-08 (a B580, #123: the mixers' kernels at
  // 4K 900 -> 231 ms; a B390, #126: 276 -> 289 tok/s, one order). On Xe-LPG too since the same day: the laptop's 125H,
  // Qwen4 UD-IQ4_XS pp4096 A B B A, fast +7.6 %, precise +10 %; dramaDM's 125H (#129) precise 183.27 -> 199.38 tok/s,
  // the mixers 4,053 -> 620 / 542 ms. Not the 140T until its owner measures it. Off elsewhere until measured
  bool hc_w8 = false;
  // moe_rg's XMX form on 16 lanes in tiles of 32 / 64 slots (decode_moe.cl -DRG_TM, ARC_MOE_RG_TM; bit for bit, each
  // slot's steps the 16-slot tile's): each weight row decoded once for 32 / 64 slots, not once per 16. 0 scratch
  // messages, ocloc 26.40, bmg-g21 / bmg-g31 / lnl-m / ptl-h, every XMX expert type and the fold. 16 on every kind until
  // a card measures it (item 7 step 1, 2026-12-08). (Last: the rows above are positional; a field put before hc_w8 took
  // its value, the tile 1 and hc_w8 off, caught by the laptop's first-use check)
  int moe_rg_tm = 16;
};

// (one row a kind, in Kind's order)
inline const KindEntry& kind_entry(Kind k) {
  static const KindEntry e[(int)Kind::Count] = {
      {Kind::XeLP, false, false, 0, 16, 2, 17, 2, 8, 1, 4, 1, false, kAttnXeLP},
      {Kind::XeLPG, false, false, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXeLPG, true, 16, false, false, true},
      {Kind::XeLPGPlus, false, false, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXeLPGPlus},
      {Kind::Xe2LPG, false, true, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXmx16},
      {Kind::Xe3LPG, false, true, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXmx16, true, 16, false, false, true},
      {Kind::XeHPG, true, false, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnDp4a, true},
      {Kind::Xe2HPG, true, true, 1280, 16, 1, 17, 4, 8, 1, 4, 1, true, kAttnXe2HPG, true, 16, true, true, true},
      {Kind::XeHPC, true, true, -1, 16, 1, 17, 4, 8, 4, 8, 4, false, kAttnXeHPC},
  };
  const int i = (int)k;
  return e[i < 0 || i >= (int)Kind::Count ? 0 : i];
}

// One GPU's defaults: its kind's entry with the facts that vary inside a kind
struct GpuDefaults {
  bool gemv_rules = false;  // the 16-lane cards' GEMV rules (discrete, 16 lanes, DPAS offered)
  int gemv_pf = 0;          // the one-token GEMV's reads ahead: 0 none, 1 -DGEMV_DB (dense), 2 -DGEMV_PF (MoE)
  bool gemv_wave = false;   // the GEMVs' rows by the GPU's thread count (ARC_GEMV_WAVE): 2-8 rows, and ...
  int t1_by_type = 0;       // ... one token unless this says otherwise (KindEntry::t1_by_type, resolved: 0 / 1 / -1)
  bool grf128 = false;      // the GEMMs' and 2-8 rows' GEMVs' default register file (128) where the xe2_ switches are on
  int tile_tm = 16, tile_cg = 1, tile_split_sb = 17, tile_rgroup = 4, tile_wgy_max = 8;
  int moe_gr_gu = 1, moe_gr_dn = 4, moe_cg = 1;  // the experts' (KindEntry's)
  int moe_rl_gu = 1, moe_rl_dn = 1;  // one token's row groups a sub-group (ARC_MOE_RL_GU / _DN; 1 on every kind until measured)
  bool moe_grf128 = false;  // moe_gemm's tiles in 128 registers: the entry's, where DPAS is offered
  // the W8 tile's layouts with mins (gemm.cl QTYPE 102 / 103) at their former tokens a step (TP 16 / 8): the kinds with
  // 64-byte registers (the entry's lanes16), where those forms never spilled (ocloc 26.40, bmg-g21 / bmg-g31 / lnl-m /
  // ptl-h), so the smaller TP that removes the 32-byte-register kinds' spill (2026-12-07) would only be an unmeasured
  // speed change there; gemm.cl -DW8M_TP_KEEP. At 256 registers only: the discrete cards' 128 spilled with it
  // (gemm_kernel, 2026-12-08)
  bool w8min_tp_keep = false;
  // the W8 tile's layouts without mins (gemm.cl QTYPE 100 / 101) at TP 8: Xe-LP, the 32-byte-register kind with no
  // 256-register mode, where TP 16 spills (3,008 / 13,408 bytes a thread, #76). gemm.cl -DW8_TP8. The kinds with
  // 64-byte registers keep TP 16 (w8min_tp_keep's opposite)
  bool w8_tp8 = false;
  // the W8 tile's QTYPE 100 (Q6_K) at TP 4: Xe-LP too (13,408 B/thread at TP 8, 4,320 at TP 4, #76). gemm.cl -DW8_TP4
  bool w8_tp4 = false;
  bool moe_rg_kq = false;  // (KindEntry::moe_rg_kq)
  int moe_rg_th = 16;      // (KindEntry::moe_rg_th)
  int moe_rg_tm = 16;      // (KindEntry::moe_rg_tm)
  bool moe_rg_xmx = false, moe_rg_fold = false, hc_w8 = false;  // (KindEntry's)
  bool moe_q2_gemm = false;  // a two-pass model's long chunks' gate / up through decode + GEMM (expert.h q2gemm)

  // decode_w8_sb (decode.cl) with its superblock loops unrolled (-DW8_UNROLL; ARC_W8SB_UNROLL=0 / 1): on the kinds with
  // 64-byte registers (lanes16), where the rolled loops read the superblock's copy at run-time offsets and it went to
  // private memory, ocloc 26.40 bmg-g21 / bmg-g31 / lnl-m / ptl-h: Q6_K 22, IQ4_XS 18, Q4_K with mins 34, requantized
  // Q4_K 82, Q2_K 62 scratch messages, at 128 or 256 alike; unrolled 0 (Q3_K, Q5_K, IQ types, Q4_1, XCACHE included),
  // but requantized Q4_K / Q2_K 15-22 at 128 on bmg / lnl-m, 0 at 256 (ptl-h 0 at 128, 2-19 at 256): w8sb_q4k256 builds
  // those forms at 256. The 32-byte-register kinds keep the rolled loops
  // (unrolled, mtl-h / dg2-g10 spill 14-16 in requantized Q4_K, rolled 0). 2026-12-08
  bool w8sb_unroll = false, w8sb_q4k256 = false;

  // the per-tile expert kernels' (moe_gateup_q / moe_down_q) smaller forms at 256 registers where they spill at 128:
  // the 140T and Alchemist (32-byte registers; their owners' driver 26.40 spills these forms, an A770's logs #125). Not
  // Xe-LPG: the laptop's 125H (Windows driver 9175) took Qwen4 fast pp512 at 128-token chunks 203.6 / 207.7 -> 196.7 /
  // 195.2 tok/s with them (A B B A, 2026-12-08); ARC_MOE_SMALL_GRF=256 there to try. Not Xe-LP (no 256 mode). Which
  // forms: zero/gemm/strategies/expert.h, 2026-12-08
  bool moe_small256 = false;
};
inline GpuDefaults defaults_for(Kind k, bool dpas, int threads, bool moe) {
  const KindEntry& e = kind_entry(k);
  GpuDefaults d;
  d.gemv_rules = e.discrete && e.lanes16 && dpas;
  d.gemv_pf = d.gemv_rules ? (moe ? 2 : 1) : (k == Kind::XeLP ? 1 : 0);  // (Xe-LP: DB mode too, +12% decode on the laptop, #76)
  d.gemv_wave = d.gemv_rules;
  // (1: by type unless ARC_GEMV_WAVE is set, on the cards with the GEMV rules; -1: by type always, DPAS or not, the
  //  wave forced or not, as xehpc_on was)
  d.t1_by_type = e.t1_by_type < 0 ? -1
                 : d.gemv_rules && e.t1_by_type > 0 && threads > 0 && threads <= e.t1_by_type ? 1 : 0;
  d.grf128 = e.lanes16;
  d.tile_tm = e.tile_tm, d.tile_cg = e.tile_cg, d.tile_split_sb = e.tile_split_sb, d.tile_rgroup = e.tile_rgroup;
  d.tile_wgy_max = e.tile_wgy_max;
  d.moe_gr_gu = e.moe_gr_gu, d.moe_gr_dn = e.moe_gr_dn, d.moe_cg = e.moe_cg;
  d.moe_grf128 = e.moe_grf128 && dpas;
  d.w8min_tp_keep = e.lanes16;
  d.w8_tp8 = k == Kind::XeLP;  // (Xe-LP only: the other 32-byte-register kind, Xe-LPG, has its own measured TP)
  d.w8_tp4 = k == Kind::XeLP;
  d.moe_rg_kq = e.moe_rg_kq;
  d.moe_rg_th = e.moe_rg_th;
  d.moe_rg_tm = e.moe_rg_tm;
  d.moe_rg_xmx = e.moe_rg_xmx, d.moe_rg_fold = e.moe_rg_fold, d.hc_w8 = e.hc_w8;
  // (Xe-LPG, 2026-12-08: the laptop's 125H, Qwen4 UD-IQ4_XS precise mode pp4096 A B B A 238.4 -> 279.2 tok/s, its
  //  IQ4_XS gate / up 4,913 -> 1,808 ms plus 676 ms of decode_w8, KL against f32 as moe_rg's; the other kinds
  //  unmeasured)
  d.moe_q2_gemm = k == Kind::XeLPG;

  d.w8sb_unroll = e.lanes16 || k == Kind::XeLP;  // (Xe-LP too: the unrolled requantization loops are faster on this driver, 620 -> 382 ms, spills the same)
  d.w8sb_q4k256 = e.lanes16 && k != Kind::Xe3LPG;

  d.moe_small256 = k == Kind::XeLPGPlus || k == Kind::XeHPG;
  return d;
}

}  // namespace gemm
