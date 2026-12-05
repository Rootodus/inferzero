// A part of class Engine (zero/engine.h), included inside the class body through zero/gemm/layer.h: the attention
// strategy's Engine side (the prompt-attention tuning plan's step A, 2026-12-05). The plan (gemm::AttnPlan,
// zero/gemm/attn_plan.h) is built once an engine from its GPU kind's entry and the switches (ARC_ATTN_PLAN, and the
// older ones it aliases); the Qwen models' route functions read it: layer_attn / qsa_attention / qsa_float_attention
// (engine_qwen.h), attn_decode_rows (engine.h), the XMX forms' set-up (zero/xe2/engine_xe2.h attnx_* / attnfx_*).
// Today's values everywhere, so the same kernels, options and launches as before. Gemma 4's attention
// (engine_gemma.h) and Inkling's (ink_attn) do not read it; attn_hs / attn_tpw keep Gemma's own rule.

mutable std::once_flag attn_once_;
mutable gemm::AttnPlan attn_plan_;
const gemm::AttnPlan& attn_plan() const {
  std::call_once(attn_once_, [this] {
    gemm::AttnIn in;
    in.kind = gemm_kind(), in.dpas = cl_.xmx, in.integrated = zrt::integrated();
    in.hpg = hp.n_head_kv > 0 ? hp.n_head / hp.n_head_kv : 1;
    in.hd = hp.head_dim, in.fx_hd = hp.qwen3 ? hp.head_dim : 256, in.gemma = hp.gemma;
    const gemm::AttnEnv env = gemm::attn_env_read();
    std::string notes;
    attn_plan_ = gemm::plan_attention(in, env, &notes);
    // (said once a process: the engines of a split read the same switches)
    static std::atomic<bool> said{false};
    if (!said.exchange(true)) {
      if (!env.plan.empty())
        zlog::eprintf("inferzero: ARC_ATTN_PLAN=%s%s%s\n", env.plan.c_str(), notes.empty() ? "" : ": ", notes.c_str());
      else if (!notes.empty())
        zlog::eprintf("inferzero: attention plan: %s\n", notes.c_str());
      // (the older switches, aliases of ARC_ATTN_PLAN's keys: one line each, they keep working)
      if (env.qwen_ps_set) zlog::eprintf("inferzero: ARC_QWEN_PS is an alias of ARC_ATTN_PLAN's ps keys (ps,pns=,phg=,ptt=,ptpw=,from=)\n");
      if (env.fx_wg_set) zlog::eprintf("inferzero: ARC_ATTN_FX_WG is an alias of ARC_ATTN_PLAN's keys nt=,nh=\n");
      if (env.fa_gq_set) zlog::eprintf("inferzero: ARC_ATTN_FA_GQ is an alias of ARC_ATTN_PLAN's key gq=\n");
    }
  });
  return attn_plan_;
}
// attn_q8's work-group: 16 x its sub-groups a token x its tokens (512 by default; attn_tpw, attn_nsp: Gemma's too)
int attn_lsz() const { return 16 * attn_nsp() * attn_tpw(); }
// The driver's limit for a hand-set work-group, read from the built kernel (the plan's 512 cap for the 256-register
// builds is the backstop, zero/gemm/attn_plan.h): a key past it goes back to the kind's default with one line, said
// once a process, instead of a refused launch ending the run (2026-12-05)
void attn_wg_drop(const char* key, const char* kern, int lsz, uint32_t limit) const {
  static std::mutex mu;
  static std::set<std::string> said;
  std::lock_guard<std::mutex> g(mu);
  if (said.insert(kern).second) {
    if (limit)
      zlog::eprintf("inferzero: ARC_ATTN_PLAN: %s left out: %s's work-group %d is past the driver's limit for it (%u)\n",
                    key, kern, lsz, limit);
    else
      zlog::eprintf("inferzero: ARC_ATTN_PLAN: %s left out: the driver refused %s's work-group %d\n", key, kern, lsz);
  }
}
// attn_q8 (and its sparse masks' form) built with the plan's tokens a work-group: opts(tpw) gives its build options.
// A tpw whose work-group the built kernel cannot take goes back to the default, 32 / nsp (512 work-items)
// (the plan's k4, K's tile read as uint4, joins the options of the Qwen routes only: Gemma's attn_q8 builds as before)
// (wide: the plain prompt chunks' kernel, where the plan's s32 builds attn_q8w, the 32-lane form, instead; its build
//  or work-group refused, s32 goes back to off with one line and attn_q8 is built)
bool attn_q8_s32_ = false;  // (k_attn_q8_ is attn_q8w: its launch takes 32 x nsp x tpw_s32 work-items)
// k_attn_q8_'s launch over M rows and nkv kv heads (attn_q8, its XMX form, or attn_q8w)
void attn_q8_grid(int M, int nkv, size_t gws[2], size_t lws[2]) const {
  const int tpw = attn_q8_s32_ ? attn_plan().tpw_s32() : attn_tpw();
  const int lsz = attn_q8_s32_ ? 32 * attn_nsp() * tpw : attn_lsz();
  gws[0] = (size_t)(M + tpw - 1) / tpw * lsz, gws[1] = (size_t)nkv, lws[0] = (size_t)lsz, lws[1] = 1;
}
template <class F> cl_kernel attn_q8_kernel(F opts0, bool wide = false) {
  if (wide) attn_q8_s32_ = false;
  if (wide && !hp.gemma && attn_plan().s32) {
    const int tw = attn_plan().tpw_s32(), lsz = 32 * attn_nsp() * tw;
    try {
      cl_kernel k = kernel("ops", opts0(tw) + " -DQ8_S32", "attn_q8w");
      uint32_t lim = 0;
      if (k && kernel_group_fits(k, (uint32_t)lsz, &lim)) return attn_q8_s32_ = true, k;
      attn_wg_drop("s32=1", "attn_q8w", lsz, lim);
    } catch (const std::exception& e) {
      zlog::eprintf("inferzero: ARC_ATTN_PLAN: s32=1 left out: attn_q8w did not build (%s)\n", e.what());
    }
    attn_plan_.s32 = false;
  }
  const std::string k4 = !hp.gemma && attn_plan().k4 ? " -DQ8_K4" : "";
  auto opts = [&](int tpw) { return opts0(tpw) + k4; };
  cl_kernel k = kernel("ops", opts(attn_tpw()), "attn_q8");
  if (hp.gemma) return k;
  uint32_t lim = 0;
  if (kernel_group_fits(k, (uint32_t)attn_lsz(), &lim)) return k;
  attn_wg_drop(("tpw=" + std::to_string(attn_tpw())).c_str(), "attn_q8", attn_lsz(), lim);
  attn_plan_.tpw = 32 / attn_nsp();
  return kernel("ops", opts(attn_tpw()), "attn_q8");
}
// attn_ps's work-group (16 x its head groups x tokens a sub-group's share x dim groups) and kernel; nullptr when the
// built kernel cannot take it: the ps keys go back to off (pns 0) and the chunk takes the route after it
int attn_ps_lsz() const {
  const gemm::AttnPlan& ap = attn_plan();
  return 16 * (hp.n_head / hp.n_head_kv / ap.ps_phg) * (ap.ps_tpw / ap.ps_ptt) * ap.ps_pns;
}
cl_kernel attn_ps_kernel(int hd) {
  const gemm::AttnPlan& ap = attn_plan();
  const int hpg = hp.n_head / hp.n_head_kv, lsz = attn_ps_lsz();
  cl_kernel k = kernel("ops", "-cl-intel-256-GRF-per-thread -DHD=" + std::to_string(hd) + " -DHPG=" + std::to_string(hpg) +
                                  " -DHS=" + std::to_string(attn_hs()) + " -DTPW=" + std::to_string(ap.ps_tpw) +
                                  " -DPNS=" + std::to_string(ap.ps_pns) + " -DPHG=" + std::to_string(ap.ps_phg) +
                                  " -DPTT=" + std::to_string(ap.ps_ptt) + sb_opt(hd), "attn_ps");
  uint32_t lim = 0;
  if (kernel_group_fits(k, (uint32_t)lsz, &lim)) return k;
  attn_wg_drop("the ps keys", "attn_ps", lsz, lim);
  attn_plan_.ps_pns = 0;
  return nullptr;
}
bool attn_q8x_on_ = false;  // (k_attn_q8_ is the XMX form: attnx_init built it, its check passed)

static gemm::Route attn_catalog_route(gemm::AttnRoute r) {
  switch (r) {
    case gemm::AttnRoute::Q8: return gemm::Route::AttnQ8;
    case gemm::AttnRoute::Q8x: return gemm::Route::AttnQ8x;
    case gemm::AttnRoute::Ps: return gemm::Route::AttnPs;
    case gemm::AttnRoute::Fx: return gemm::Route::AttnFx;
    case gemm::AttnRoute::Fa: return gemm::Route::AttnFa;
    default: return gemm::Route::AttnDec;
  }
}
// The route of one layer's attention over T rows from position p0 (layer_attn's order): the float attention where
// the model keeps float K / V (Qwen4 / Flash Next precise); the sparse masks' attn_q8 -DQSA / attn_decode -DQSA; up to
// 8 rows the decode; a prompt chunk by the plan (attn_prompt_route)
gemm::AttnRoute attn_route(bool sparse, int T, int p0) const {
  if (!opt.attn_int8) return gemm::AttnRoute::Fa;
  if (sparse) return T > 8 ? gemm::AttnRoute::Q8 : gemm::AttnRoute::Dec;
  if (T <= 8) return gemm::AttnRoute::Dec;
  return gemm::attn_prompt_route(attn_plan(), T, p0, k_attn_fx_ != nullptr, attn_q8x_on_);
}
// ARC_GEMM_PLAN=1: the attention's line, once a distinct plan an engine, with its catalog entry (a route the kind's
// catalog lacks is said, as the GEMMs' check mode does)
void attn_note(gemm::AttnRoute r, int T, const char* why) {
  if (!plan_on()) return;
  const gemm::Shape s = gemm::shape_of(T);
  const gemm::Route cr = attn_catalog_route(r);
  const gemm::Entry* e = gemm_catalog().find(cr, gemm::OpKind::Attn, s);
  const std::string par = gemm::attn_plan_text(attn_plan(), r);
  const std::string key = std::string("attention|") + gemm::route_name(cr) + "|" + gemm::shape_name(s) + "|" + why + "|" + par;
  if (!gemm_plans_.insert(key).second) return;
  if (!e)
    LOG_WRN("gemm-layer: route %s for %s rows (attention) is not in GPU kind %s's catalog\n", gemm::route_name(cr),
            gemm::shape_name(s), gemm::kind_name(gemm_kind()));
  LOG_INF("gemm-layer plan: attention | hpg %d hd %d | T %s -> %s (%s) | %s | entry: %s\n", hp.n_head / hp.n_head_kv,
          hp.head_dim, gemm::shape_name(s), gemm::route_name(cr), why, par.c_str(), e ? e->kernels : "none");
}
