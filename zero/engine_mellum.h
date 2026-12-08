// Mellum 2.1 (JetBrains/Mellum2.1-12B-A2.5B-Instruct): 3:1 SWA + GQA MoE, GGUF arch "mellum".
// A part of class Engine (zero/engine.h), included inside the class body at line ~2228 (after engine_qwen.h).
// Reuses: Qwen3-MoE's attention path (engine_qwen.h layer_qwen3_attn), MoE expert dispatch (engine_moe.h layer_moe),
//         Inkling 2's sliding_window_pattern parsing (engine_inkling.h), the engine's gemm/gemv kernels.
// Phase 1: stubs only (load_hparams/load_weights/alloc_buffers/run_layer/ctx_bytes throw or return 0).
// Phase 2 will fill load_hparams_mellum; Phase 3 load_weights_mellum; Phase 4 alloc_buffers_mellum; Phase 5 run_layer_mellum.

  struct MellumHp {
    bool loaded = false;
    // populated by load_hparams_mellum in Phase 2:
    // n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, n_vocab,
    // n_expert, n_expert_used, n_ff_exp, n_swa,
    // eps, rope_base, swa (vector<int>, per-layer pattern)
  };
  MellumHp mellum_;

  void load_hparams_mellum() {
    throw std::runtime_error("mellum: load_hparams_mellum not implemented yet (Phase 2)");
  }
  void load_weights_mellum() {
    throw std::runtime_error("mellum: load_weights_mellum not implemented yet (Phase 3)");
  }
  void alloc_buffers_mellum() {
    throw std::runtime_error("mellum: alloc_buffers_mellum not implemented yet (Phase 4)");
  }
  void run_layer_mellum(Layer& L, int T, int Mp) {
    (void)L; (void)T; (void)Mp;
    throw std::runtime_error("mellum: run_layer_mellum not implemented yet (Phase 5)");
  }
  int ctx_bytes_mellum() const { return 0; }
