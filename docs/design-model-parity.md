# Design: every model gets every feature, from shared code

The user, 2026-12-01: "make sure there is no gap in the implementation of all models, like qwen supports literally
everything while other models only single GPU", and "employ as much reusable code so once one model is fast,
everything else using the code is also fast". Plan it "tidy, effective, efficient and scalable".

The shared GEMM layer ([design-shared-gemm.md](design-shared-gemm.md)) does this for matrix products. This design does
it for everything around them: the splits over several GPUs, batched slots, drafting, sessions, memory tiers and
encoders. The queue entry is item 9 of [plan-2026-11-30.md](plan-2026-11-30.md).

## 1. Where it stands (read from the code at 998e09a)

| Model | Tensor parallel | Layer split | Slots | Drafting | Sessions / prompt cache | CPU experts | Images / audio | Server |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5 / 3.8 dense | yes | yes | yes | MTP, DFlash2, copy | yes | n/a | images | yes |
| Qwen3.6 35B-A3B | yes | yes | yes | MTP, DFlash2, copy | yes | yes | images | yes |
| the same, GSQ experts | **no** | **no** | yes | yes | yes | **no** (no streaming either) | images | yes |
| Flash Next | yes | **no** | **partial** (precise mode: turns) | MTP, DFlash2, copy | **partial** (none in precise mode) | yes | images | yes |
| Qwen3 dense | **no** | untested | yes | **none** | yes | n/a | **deepstack VL refused** | **partial**, not in the catalog |
| Gemma 4 (dense, 26B MoE, E2B / E4B) | **no** | **no** | yes | own drafter, copy; DFlash2 refused | yes | **no** (26B) | images, audio | yes |
| DeepSeek-V4.1 | yes | **no** | **refused** | **refused** | yes (own layout) | yes | **refused** | **no template**, not in the catalog |
| Inkling 2 Mini | **refused** | **refused** | **one** | **MTP / DFlash2 refused**, DSpark; copy unreachable | **no disk sessions** | **no** | **refused** | yes |

On any split model, Qwen included, the server turns off drafting, images, saved prompts and sessions
(`tools/server_load.h:136-152`, `zero/mgpu/engine_pp.h:61-72`). So "Qwen supports everything" holds on one GPU only.

Why the gaps exist: each feature is written against a model's own forward pass. Tensor parallel knows the shapes of
Qwen's layers (`mgpu/engine_tp_shard.h:95-105`), slots know Qwen's KV layout (`engine_slots.h:301`), sessions know
int8 attention rows (`engine_sessions.h:20-51`). A new model has to be taught to each of them again, and most weren't.
Fixing models one by one would rebuild the gap with the next model.

## 2. The design: blocks with a contract

A model is a sequence of **blocks**. Each block kind is written once and owns everything about itself; each feature
is written once against the contract and works for every block kind that fulfils it.

**Block kinds** (today's code, gathered): attention (full, sliding, QSA, DeepSeek's compressed attention, Inkling's
global / sliding with convs), DeltaNet (Qwen3.5 / 3.8), dense FFN, MoE FFN (standard, GSQ, Gemma's fused gate_up,
Inkling's situ), hyper-connection mixes (Flash Next, DeepSeek), PLE (Gemma E2B / E4B), Inkling's loop controller, the
head, and the drafters (MTP block, DFlash2, DSpark, Gemma's drafter).

**The contract**, what every block kind provides:
1. `forward(rows, slots)`: one pass over any number of rows from any number of slots (generation, prompt chunks,
   batched decoding and draft verification are the same call). Its products go through the shared GEMM layer.
2. **State**: its per-slot state described as typed regions (KV rows, recurrent state, conv tails, compressed caches),
   with bytes per token and fixed bytes. From that one description come `--ctx auto` (`ctx_bytes`), slot allocation,
   snapshots, saved sessions and the prompt cache, with no per-model code.
3. **Split rules**: how its weights and state divide over a tensor split (by heads, by experts, replicated) and which
   sums it needs (`tp.cl`); for a layer split, what it hands to the next stage (the residual rows, a hyper-connection
   stream). The splits are then generic runners over blocks.
4. **Weights**: its matrices as `GemmOp`s with their types; the memory plans (resident, just-in-time, host) and the
   expert tiers (GPU cache, RAM tier, SSD file, CPU experts) work on those, so every MoE block kind gets every tier and
   every type the tiers take (float experts as Q8_0 records, NVFP4 converted on load: item 7).

**Features written once against the contract:**

| Feature | Today | After |
|---|---|---|
| Tensor parallel | shapes of Qwen layers hard-coded | runner over blocks' split rules |
| Layer split | Qwen dense / standard MoE | runner over block ranges, the hand-off from the block |
| Slots, batched decoding | Qwen's KV layout | from the state description |
| Drafting (MTP, DFlash2, DSpark, copy) | per model, off on splits | a drafter is a block; verification is `forward` with rows; copy drafting in front of any drafter |
| Snapshots, sessions, prompt cache | int8 attention rows, Inkling none | from the state description, per shard / stage on splits |
| Memory tiers, CPU experts | standard MoE only | every MoE block kind |
| Encoders | one GPU, refused on splits | the encoder on one GPU of the split, its rows sent like any input |

**Speed goes everywhere:** a faster attention, MoE or DeltaNet block (or GEMM below it) is faster in every model that
uses the block, on every split and slot count. Model-specific steps that truly differ (Inkling's loop, DeepSeek's
compressor and indexer) stay in their own files as block kinds of their own and fulfil the same contract.

**Scales:** a new model is a list of existing blocks plus any new block kind; a new feature is written once. The
reviewer's checklist (CONTRIBUTING.md 3.2) becomes "every block kind fulfils the contract", checked by one test per
contract part over every block kind (tiny models from `tools/make_tiny_*`, `ARC_TP_SIM=1` for the splits).

**Rules held throughout:** bit-identical where nothing should change (golden hashes before and after each step), KL
by the rule where values move, no new spills, extra memory only from free room or opt-in, every `.ps1` in 5.1 and 7,
the iGPU path unchanged by discrete-only work.

## 3. Order

**A. Fixes now, no design needed** (small, one branch, after the current Inkling branches):
1. The docs that claim what the code refuses: `serverz --help` and USAGE.md (DeepSeek with `--slots` on `--gpus`;
   Flash Next batching in precise mode), README (DeepSeek listed but not in the catalog; BF16 MoE refused, though
   Inkling takes it), docs/multi-gpu.md (the layer split's list without Inkling), CONTRIBUTING.md 3.3 (Inkling as the
   example while it misses most rows). Every refusal says what works instead.
2. Float experts as Q8_0 records for every MoE model (Inkling's `float_to_q8` path, shared).
3. Copy drafting in front of DSpark (Inkling).
4. DeepSeek-V4.1: its chat template and tool parser, and its catalog entry; Qwen3's catalog entry.

**B. The contract, built on the shared GEMM layer's pilot:** after Phase 2 (the 27B) the dense and DeltaNet blocks
already call the layer; they get the contract first (state description, split rules), and the existing Qwen features
are moved onto it bit for bit. Checkpoint, as design-shared-gemm 2a: the 27B's tensor split, layer split, slots and
sessions run through the generic runners with the same logits, from less code.

**C. Each model onto the contract, by users affected:**
1. Gemma 4 (every size): tensor parallel and the layer split, its drafter on splits; CPU experts for the 26B.
2. Inkling 2: both splits (item 7's addition), slots, disk sessions, MTP / DFlash2 where a file has them, CPU
   experts.
3. The split features for every model: drafting, images and sessions on `--gpus` / `--split layer`.
4. Flash Next and DeepSeek on the layer split; DeepSeek's slots and drafting; Flash Next's batched precise mode.
5. GSQ experts in the expert file and on both splits.
6. Encoders: Qwen3-VL deepstack, Inkling's projector, DeepSeek's if its files have one.

Each model's step ends with its row of the table above all "yes", checked on the laptop (`ARC_TP_SIM=1` for splits)
and then on contributors' cards: 1 / 2 / 3 / 4 GPUs, Windows and Linux.

## 4. Done when

The table in section 1 has no "no", "refused" or "partial" left except agreed exceptions written into it with their
reason, and CONTRIBUTING.md 3.2's model checklist is replaced by the contract's tests.
