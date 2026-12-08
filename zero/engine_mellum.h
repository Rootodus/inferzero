// Mellum 2.1 (JetBrains/Mellum2.1-12B-A2.5B-Instruct): 3:1 SWA + GQA MoE, GGUF arch "mellum".
// A part of class Engine (zero/engine.h), included inside the class body after engine_qwen.h.
// Reuses: Qwen3-MoE's attention path (engine_qwen.h layer_qwen3_attn), MoE expert dispatch (engine_moe.h layer_moe),
//         Inkling 2's sliding_window_pattern parsing (engine_inkling.h), the engine's gemm/gemv kernels.
// Phase 2: load_hparams_mellum reads the GGUF "mellum.*" keys and the sliding_window_pattern.
// Phases 3-5 (load_weights, alloc_buffers, run_layer) are stubs that throw.

  struct MellumHp {
    bool loaded = false;
    // populated by load_hparams_mellum; kept per-engine for the forward pass to read
  };
  MellumHp mellum_;

  void load_hparams_mellum() {
    const std::string a = hp.arch;  // "mellum"
    auto I = [&](const std::string& k, int64_t def = -1) {
      const int64_t v = f_.get_int(a + "." + k, def);
      if (v < 0) throw std::runtime_error("mellum: missing hparam " + k);
      return (int)v;
    };
    auto Fl = [&](const std::string& k, double def) { return (float)f_.get_float(a + "." + k, def); };

    hp.mellum = true;
    hp.qwen3 = true;  // (Qwen3 attention pattern: uses ffn_norm.weight, load_attn for q/k/v/o, q_norm/k_norm)
    hp.full_attn_interval = 1;  // (no DeltaNet layers; every layer is standard attention)
    hp.n_layer = I("block_count");
    hp.n_embd = I("embedding_length");
    hp.head_dim = I("attention.key_length");
    hp.n_head = I("attention.head_count");
    hp.n_head_kv = I("attention.head_count_kv");
    hp.eps = Fl("attention.layer_norm_rms_epsilon", 1e-6);
    // (no mellum.vocab_size in the GGUF; the tokenizer array is the canonical source, as tokenizer.h uses)
    {
      const auto* toks = f_.get_strs("tokenizer.ggml.tokens");
      if (!toks) throw std::runtime_error("mellum: no tokenizer.ggml.tokens");
      hp.n_vocab = (int)toks->size();
    }

    hp.moe = true;
    hp.moe_std = true;
    hp.n_expert = I("expert_count");
    hp.n_expert_used = I("expert_used_count");
    hp.n_ff_exp = I("expert_feed_forward_length");
    hp.n_ff = hp.n_ff_exp;

    hp.n_swa = I("attention.sliding_window");
    hp.rope_base = Fl("rope.freq_base", 1e7);
    hp.rope_base_swa = Fl("rope.freq_base_swa", hp.rope_base);
    const auto* pat = f_.get_ints(a + ".attention.sliding_window_pattern");
    if (!pat || (int)pat->size() != hp.n_layer)
      throw std::runtime_error("mellum: no sliding_window_pattern per layer");
    hp.swa.assign(hp.n_layer, 0);
    hp.kv_heads.assign(hp.n_layer, hp.n_head_kv);
    for (int il = 0; il < hp.n_layer; ++il) hp.swa[il] = (*pat)[il] != 0;

    hp.n_rot = hp.head_dim;
    hp.softcap = Fl("final_logit_softcapping", 0.0);

    if (hp.n_layer <= 0 || hp.n_embd <= 0 || hp.n_head <= 0 || hp.n_head_kv <= 0)
      throw std::runtime_error("mellum: missing dimension");
    if (hp.n_head % hp.n_head_kv != 0)
      throw std::runtime_error("mellum: n_head not divisible by n_head_kv");
    if (hp.head_dim != 128)
      throw std::runtime_error("mellum: head_dim " + std::to_string(hp.head_dim) + " (only 128 supported)");
    if (hp.n_embd % 256 != 0)
      throw std::runtime_error("mellum: n_embd " + std::to_string(hp.n_embd) + " not a multiple of 256");
    if (hp.n_expert <= 0 || hp.n_expert > 256)
      throw std::runtime_error("mellum: n_expert " + std::to_string(hp.n_expert) + " (need 1-256)");
    if (hp.n_expert_used <= 0 || hp.n_expert_used > hp.n_expert)
      throw std::runtime_error("mellum: n_expert_used out of range");
    if (hp.n_swa <= 0)
      throw std::runtime_error("mellum: sliding_window must be > 0");

    tok_embd_ = &f_.get("token_embd.weight");
    if (tok_embd_->dims.size() < 2 || tok_embd_->dims[0] != (uint64_t)hp.n_embd ||
        tok_embd_->dims[1] != (uint64_t)hp.n_vocab)
      throw std::runtime_error("mellum: token_embd.weight is not n_embd x vocab_size");

    if (opt.mtp || !opt.dflash.empty() || opt.tp_size > 1)
      throw std::runtime_error("Mellum: the MTP / DFlash2 drafters and several GPUs are not supported yet");

    mellum_.loaded = true;
  }
  void alloc_buffers_mellum() {
    throw std::runtime_error("mellum: alloc_buffers_mellum not implemented yet (Phase 4)");
  }
  void run_layer_mellum(Layer& L, int T, int Mp) {
    // Mellum = Qwen3-style attention (RMSNorm, QK-norm, GQA, rope) + MoE FFN (all 28 layers).
    // layer_attn dispatches to layer_qwen3_attn (hp.qwen3 = true): pre-norm + attention + residual into x_.
    // layer_moe: pre-FFN norm (L.post_norm = ffn_norm.weight) + router + experts + residual into x_.
    // SWA: layer_qwen3_attn's fa uses w=0 (full attention); for --bench-pp 1 (T=1) that is correct.
    // For longer contexts, a SWA variant (win = hp.n_swa on hp.swa[il] layers) is needed later (Phase 6).
    layer_attn(L, T, Mp);
    layer_moe(L, T, Mp);
  }
  int ctx_bytes_mellum() const { return 0; }
