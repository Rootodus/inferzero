// Mellum 2.1 (JetBrains/Mellum2.1-12B-A2.5B-Instruct): 3:1 SWA + GQA MoE, GGUF arch "mellum".
// A part of class Engine (zero/engine.h), included inside the class body after engine_qwen.h.
// Phase 5 complete: the model loads, prefills, and generates.

  struct MellumHp {
    bool loaded = false;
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
    hp.qwen3 = true;
    hp.full_attn_interval = 1;
    hp.n_layer = I("block_count");
    hp.n_embd = I("embedding_length");
    hp.head_dim = I("attention.key_length");
    hp.n_head = I("attention.head_count");
    hp.n_head_kv = I("attention.head_count_kv");
    hp.eps = Fl("attention.layer_norm_rms_epsilon", 1e-6);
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
    // (the fields the generic load_hparams() sets for qwen35moe; load_hparams_mellum returns before it.
    //  n_ff_exp_pad = 0 makes layer_moe's moe_quant launch a zero-work-item grid: the expert activations
    //  are never quantized, and the experts read stale/zero data, so the FFN contributes nothing and the
    //  LM head locks onto a fixed set of rare-token attractors (Yield, firm, concentric, ...).
    //  n_ff_shexp = 0 explicitly: Mellum has no shared expert, load_moe skips it, layer_moe skips the
    //  gate/up/down_sh path. moe_std = true: standard GGUF expert tensors, already set above, pinned here
    //  so the invariant is local to this block.)
    hp.n_ff_exp_pad = padded_k(hp.n_ff_exp);
    hp.n_ff_shexp = 0;
    hp.moe_std = true;

    hp.n_swa = I("attention.sliding_window");
    hp.rope_base = 8192000.0f; // YaRN effective base for factor=16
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

  // Mellum attention: Qwen3 tensor layout (separate q/k/v with QK norms), but the standard int8 DP4a attention path.
  void layer_mellum_attn(Layer& L, int T, int Mp) {
    const int E = hp.n_embd, nh = hp.n_head, nkv = hp.n_head_kv, hd = hp.head_dim;
    const int ldq = nh * hd + 2 * nkv * hd;  // Mellum: no gate; Q | K | V, not Q | gate | K | V
    const int a_in = act32_for(false);
    if (!L.wk.N) {
      rmsnorm_quant(x_, 0, L.attn_norm, E, Mp, T, a_in);
      linear("gemm_qkv", L.wq, Mp, big_, ldq, 0, false, a_in);
    } else {
      H8Share sh(this);
      rmsnorm_h8(x_, 0, L.attn_norm, E, Mp, T, a_in, L.wq);
      linear("gemm_q", L.wq, Mp, big_, ldq, 0, false, a_in);
      linear("gemm_k", L.wk, Mp, big_, ldq, nh * hd, false, a_in);
      linear("gemm_v", L.wv, Mp, big_, ldq, (nh + nkv) * hd, false, a_in);
    }
    if (!batch_.empty()) {
      const cl_mem qi0 = qi_, qsc0 = qsc_, o0 = o_;
      for (const BatchSeq& q : batch_) {
        point_to(q.slot);
        float eps = hp.eps, theta_scale = std::pow(hp.rope_base, -2.0f / hp.n_rot), kq_scale = 1.0f / std::sqrt((float)hd);
        int p0 = q.pos, nr = hp.n_rot, cx = ctx, f32a = opt.attn_int8 ? 0 : 1, rs = q.rs, ur = 0, Tq = q.n;
        struct alignas(16) Int4 { int x, y, z, w; } sect = {hp.rope_sect[0], hp.rope_sect[1], hp.rope_sect[2], hp.rope_sect[3]};
        qi_ = from(qi0, (size_t)q.row * nh * hd);
        qsc_ = from(qsc0, (size_t)q.row * nh * 4);
        o_ = from(o0, (size_t)q.row * nh * hd * 4);
        set_args(k_attn_prep_, 0, from(big_, (size_t)q.row * ldq * 4), ldq, nh, nkv, L.q_norm, L.k_norm, Tq, p0, eps,
                 theta_scale, nr, kq_scale, qrope_, L.kc, L.vc, cx, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, f32a, rs, qsc_, ur, sect);
        size_t gws[2] = {(size_t)(nh + nkv) * 16, (size_t)Tq}, lws[2] = {16, 1};
        run("attn_prep", k_attn_prep_, 2, gws, lws);
        attn_decode_rows("attention", L, ctx, nkv, nh / nkv, hd, q.pos, Tq, 0);
      }
      qi_ = qi0;
      qsc_ = qsc0;
      o_ = o0;
    } else {
      float eps = hp.eps, theta_scale = std::pow(hp.rope_base, -2.0f / hp.n_rot), kq_scale = 1.0f / std::sqrt((float)hd);
      int p0 = pos, nr = hp.n_rot, cx = ctx, f32a = opt.attn_int8 ? 0 : 1, rs = rope_shift, ur = use_rpos_;
      struct alignas(16) Int4 { int x, y, z, w; } sect = {hp.rope_sect[0], hp.rope_sect[1], hp.rope_sect[2], hp.rope_sect[3]};
      set_args(k_attn_prep_, 0, big_, ldq, nh, nkv, L.q_norm, L.k_norm, T, p0, eps, theta_scale, nr, kq_scale, qrope_,
               L.kc, L.vc, cx, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, f32a, rs, rpos_ ? rpos_ : qsc_, ur, sect);
      size_t gws[2] = {(size_t)(nh + nkv) * 16, (size_t)T}, lws[2] = {16, 1};
      run("attn_prep", k_attn_prep_, 2, gws, lws);
    }
    int win = hp.swa[L.il] ? hp.n_swa : 0;
    if (win > 0) win = std::min(win, pos + T);
    if (T > 8) {
      int p0 = pos, cx = ctx, nlo = -1, nhi = -1;
      set_args(k_attn_q8_, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cx, nh, p0, T, o_, win, nlo, nhi);
      const int tpw = attn_tpw(), lsz = attn_lsz();
      size_t gws[2] = {(size_t)(T + tpw - 1) / tpw * lsz, (size_t)nkv}, lws[2] = {(size_t)lsz, 1};
      launch_bytes(attn_bytes(nkv, hd, pos + T, T, nh, 0));
      run("attention", k_attn_q8_, 2, gws, lws);
    } else {
      attn_decode_rows("attention", L, ctx, nkv, nh / nkv, hd, pos, T, win);
    }
    const int a_out = act32_for(true);
    quant_rows(o_, nh * hd, Mp, T, a_out);
    linear("gemm_o", L.wo, Mp, x_, E, 0, 1, a_out);
  }

  void run_layer_mellum(Layer& L, int T, int Mp) {
    static bool said = false;
    if (!said) { said = true; zlog::eprintf("MELLUM RUNNING: win=%d swa=%d\n", hp.swa[L.il] ? hp.n_swa : 0, hp.swa[L.il]); }
    // (ARC_DBG_MELLUM=file: the residual stream [T][E] f32 after each layer's attention and after
    //  its FFN, header {n_layer, E, T, 0}, matching ref_forward's REF_DUMP_Q3.)
    static FILE* dbg = nullptr;
    static bool dbg_opened = false;
    if (!dbg_opened) {
      dbg_opened = true;
      if (const char* p = getenv("ARC_DBG_MELLUM")) {
        dbg = fopen(p, "wb");
        if (dbg) {
          int hdr[4] = {hp.n_layer, hp.n_embd, T, 0};
          fwrite(hdr, sizeof(int), 4, dbg);
        }
      }
    }
    // (dump only the prompt pass: 2 calls per layer, then off. Generate passes are T=1
    //  and would append extra [1][E] records the reader does not expect.)
    static std::vector<int> dbg_dumped;
    if (dbg && (int)dbg_dumped.size() <= L.il) dbg_dumped.resize(L.il + 1, 0);
    auto dbg_dump = [&]() {
      if (!dbg || dbg_dumped[L.il] >= 2) return;
      zlog::eprintf("ARC_DBG_MELLUM: layer %d T=%d dump #%d\n", L.il, T, dbg_dumped[L.il]);
      std::vector<float> buf((size_t)T * hp.n_embd);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, x_, CL_TRUE, 0, buf.size() * 4, buf.data(), 0, nullptr, nullptr));
      fwrite(buf.data(), sizeof(float), buf.size(), dbg);
      ++dbg_dumped[L.il];
    };
    layer_mellum_attn(L, T, Mp);
    dbg_dump();  // attn stage
    layer_moe(L, T, Mp);
    dbg_dump();  // ffn stage
  }
