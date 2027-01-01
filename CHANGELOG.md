# Changelog

## Unreleased

### Changed

- `PretrainConfig.bf16_branches` (default off) also runs the GroupNorm `ln_x` over the fp32
  WKV output and casts after it (`rwkv7_x070.LNX_FP32`). 24x256, 10 seeds: held-out loss
  −0.0061 [−0.0137; +0.0014] against the fp32 stream, lower on 8/10 (the hybrid without it:
  +0.0007 over 5 seeds); step 0.80 of v2 (0.69 against 0.686 of the hybrid without it),
  memory −31 %. Gate: 12 mutations.

### Added

- `load_pretrained` opens a `.pth` without an LM head (an embedding model such as the 0.4B
  RWKV7 vector model): the head is zeros and `model.lm_head_missing = True`; `model(...)`,
  `loss` and the block-by-block backward raise, `body()` / `Embedder` / the reranker work.
  `docs/embedding.md`: such a model fixes its own terminator (65535 for that one).

### Fixed

- `tests/test_weight_stream.py` took the in-memory peak from one measurement, which varies
  9.9–21.5 MB between runs, and failed without a defect; it takes the maximum of three.

### Docs

- `docs/embedding.md`: learning rate for full top-layer weights (0.4B, 4 blocks: `1e-5` makes
  held-out loss worse, `3e-6` improves it).
- `docs/state-tuning.md`: the depth cost of a bf16 stream does not reach state-tuning (0.4B
  `.pth` and 1.5B `.rwkvq`, 3 seeds): the default stays.

## 0.5.1

### Changed

- **WKV kernels v3 are the default** (`wkv7_checkpoint.V3`; `WKV_V3=0` restores v2).
  The backward kernel splits each state column across 4 SIMD lanes (`simd_shuffle_xor`
  reductions) instead of holding three 64-float arrays per thread; the forward kernel
  splits rows across 2 lanes when `B·H <= 32`. Only the summation order changes
  (~2.5e-7 vs v2). WKV fwd+bwd: 23.3 -> 10.7 ms (B16 T512 H4), 9.8 -> 5.4 ms (B1 T512 H32);
  pretrain step 0.83-0.92x of v2 on six shapes; A/B quality 12x256, 3 seeds:
  +0.000 [-0.001; +0.002]. Gate: `tests/test_wkv_v3.py`.
- The LM loss mean (`RWKV7X070.loss`, `_loss_chunked`) and the sequential-backward CE sum
  are accumulated in fp32. With bf16 logits the reported loss value used to be rounded
  to bf16; gradients are unchanged.
- WKV v3 backward: column scalars are read from threadgroup memory at the point of use instead of
  being copied to registers, and a redundant barrier is removed. Bitwise identical; WKV fwd+bwd
  -3.7 % (register-bound kernel: 96 temp registers, 192 B spill, per gpudebug).

### Fixed

- `WorldTokenizer.decode` skips token 0 (end of text, no bytes in the World vocab) instead of
  raising `KeyError: 0`. Both generation loops in `docs/inference.md` appended 0 before `break`
  and crashed as soon as the model finished its answer; the examples now check first.

### Validated

- Every fine-tuning path runs on the v3 kernels; v2 vs v3 through the public API on Russian
  prose (0.4B `.pth`, 1.5B `.rwkvq`): LoRA (block-by-block and `grad_checkpoint`), QLoRA
  (MLX 4-bit and `.rwkvq`), top layers, state-tuning, T 4096 with `t_chunk`, packed documents.
  Held-out loss equal within ±0.001, same memory, step 0.89–1.00 of v2; `save_lora`/`load_lora`
  round trip bitwise. Generation, `Embedder` and `Reranker` give v3/v2 differences of ~1e-6.

### Added

- `wkv7_checkpoint.NATIVE_GRADS` / `WKV_NATIVE_GRADS=1` (default off): the v3 backward kernel writes
  dr..db directly in the primal dtype instead of fp32 + `astype`. Bitwise identical; pretrain step
  -0.4...0.7 %. Note: `NATIVE_INPUTS` makes the compiled pretrain step 2-4 % *slower* -- keep it off.

- `PretrainConfig.cast_wkv_output` / `--cast_wkv_output` (default off): WKV output in the
  model dtype during pretraining (bf16 residual stream). 1.5-1.6x faster and -35-40 %
  memory, but it **hurts deep models**: 24x256, 5 seeds, +0.0074 nats [-0.0012; +0.0160]
  vs the fp32 stream, worse on 4 of 5 seeds. Not recommended for pretraining; see
  `HANDOFF_opt2912.md`.
- `PretrainConfig.bf16_branches` / `--bf16_branches` (default off): hybrid precision --
  fp32 residual stream, bf16 branches (`rwkv7_x070.CAST_WKV_OUTPUT` + `RESID_FP32` for the
  duration of `pretrain()`; implies `cast_wkv_output`). 24x256: step 1.27x faster than the
  fp32 stream, -33 % memory; quality +0.0007 nats [-0.0055; +0.0069] over 5 seeds
  (1500 steps), +0.002 over 3 seeds at 4500 steps with mixed signs. Only `arch="x070"`.
  When off, module flags are not touched (bitwise unchanged). Gate:
  `tests/test_pretrain_bf16_branches.py` (9 mutations).

## 0.5.0

0.4.2 was prepared but never released; its changes (MLX 0.32.5 and the items
below `loss_chunk_tokens`) ship here.

### Changed

- **The decay `w` is computed in fp32 inside the WKV kernel** (`rwkv7_x070.W_IN_KERNEL`,
  default on). The kernel receives the raw value `w0 + B(tanh(A(x)))` and computes
  `w = exp(-e^-0.5 · sigmoid(raw))` and its gradient itself, as the official
  kernel and rwkv_lightning_cuda do. Before, `w` was rounded to the model dtype
  first: in bf16 about 40% of the values became exactly 1.0. Measured on World
  0.1B, 3 seeds, held-out windows of 2048: a LoRA adapter shows no difference when
  trained and evaluated the same way, but loses 0.002 nats when trained one way
  and run the other (old adapters on fp32 runtimes, new ones on old code);
  state-tuning gets 0.0011 better. Speed and memory are the same (within 2% and
  ±100 MB on every benchmark). **Numbers change**: outputs move by the bf16
  rounding of `w` (logit KL to fp32 on World 0.1B at T 2048: 2.1e-3 → 4.9e-5).
  `RWKV_W_IN_KERNEL=0` or `W_IN_KERNEL = False` restores the old path. The
  forward pass is bitwise equal to computing `w` in fp32 with MLX ops
  (`tests/test_wkv_w_raw.py`).

- **Requires MLX 0.32.5** (`mlx>=0.32.5`, was `>=0.31`). 0.32.5 fixed the
  scheduling of `mx.checkpoint` recomputation (ml-explore/mlx #4907): before
  it, recomputed activations of several blocks could be alive at once. Same
  model and steps, peak footprint from `/usr/bin/time -l`, M4 16 GB, bf16,
  vocab 16384, 8192 tokens per step, `grad_checkpoint=True`: 12×256
  4.7 → 3.1 GB, 18×384 7.0 → 3.7 GB, losses identical; steps 2–10% faster.
  LoRA on World 0.1B with `grad_checkpoint`: T 2048 3.88 → 3.24 GB; the
  block-by-block backward (2.23 GB) stays the default. All gates give the same
  result on 0.31.2 and 0.32.5 (`experiments/run_gates.py`).
- Since MLX 0.32 `nn.losses.cross_entropy` runs the fused Metal kernel
  `mx.fast.cross_entropy` on the GPU: the per-position loss is accumulated in
  fp32 and the softmax no longer adds `[N, V]` copies. Numbers move in the
  last digits only.
- `docs/pretraining.md`: memory section rewritten with measured numbers
  (activations scale with `batch_size × ctx_len`, not `ctx_len` alone; the
  MLX buffer cache is part of the footprint).

### Added

- **Packed documents** (`rwkv_metal.pretrain.packing.pack_documents`): documents
  share a row, each starting on a 16-token chunk boundary; the kernel restarts the
  WKV state at marked chunks (`doc_reset`, forward and both backward kernels) and
  the model restarts both token shifts (`body/loss/__call__(…, mask, doc_start)`).
  A packed row equals separate runs of its documents bitwise. LoRA on World 0.1B
  with ragged documents: ×1.97 / ×1.47 real tokens per second at median length
  250 / 600, same memory.
- **Per-token loss weights**: `model.loss(x, y, weights=)`,
  `sequential.value_and_grad(..., weights=)`, `finetune` accepts `(x, y, weights)`
  and packed batches. A negative weight is a soft unlikelihood term
  `|w| · p(target)`. `rwkv_metal.lora.segments` reads JSONL with
  `{"segments": [{"text", "train", "weight"}], "end_target"}`.
- **`LoRAConfig.t_chunk` / `StateTuneConfig.t_chunk`**
  (`sequential.value_and_grad_tchunk`): the block-by-block backward runs each
  block over T in chunks and passes the state (WKV + shifts) and its cotangent
  between them. QLoRA on 1.5B at T 8192: 7.86 → 6.10 GB with chunks of 512,
  6% slower.
- **Official state files**: `rwkv_metal.model.official_state.save_official_state` /
  `load_official_state` — `blocks.N.att.time_state` `.pth` (RWKV-PEFT), bf16 or
  fp32, without torch; `torch.load(weights_only=True)` reads the written file.
- `wkv7_checkpoint.NATIVE_INPUTS` (off): kernel inputs in their own dtype instead
  of fp32 copies. Bitwise identical, no measurable gain — kept off.
- Gates: `test_wkv_w_raw`, `test_wkv_docs`, `test_pack_model`, `test_tchunk`,
  `test_segments`, `test_official_state`. Experiments: `ab_wfp32_train.py`,
  `ab_wfp32_pretrain.py`, `ab_wfp32_report.py`, `bench_w_in_kernel.sh`,
  `bench_packing.py`, `probe_ffn_sparsity.py`, `check_tchunk_15b.py`.
- **`PretrainConfig.loss_chunk_tokens`** (off by default): head and loss in
  pieces of N positions, each an `nn.utils.checkpoint` over the head, so only
  the head input stays alive between forward and backward. Gradients match the
  unchunked path to fp32 rounding (max |Δg| 1.9e-5 at max |g| 31). Pays off only
  with a cache limit: 12×256, `cache_limit_gb=0`, 2.4 → 2.05 GB.
- **`PretrainConfig.cache_limit_gb`** (default `None` = unchanged):
  `mx.set_cache_limit` for a pretraining run. 12×256 with checkpointing:
  3.1 → 2.4 GB at `0`, about 10% slower.
- `experiments/bench_mlx_upgrade.py` (+ `.sh` wrapper with `time -l`),
  `experiments/bench_lora_ckpt_vs_seq.py`, `experiments/run_gates.py`.

## 0.4.1

### Security

- **`load_pretrained(.pth)` no longer runs code from the file.** The own pickle
  reader imported any name the file asked for; it now accepts only the names a
  tensor checkpoint needs (allow-list, no import) and refuses the rest. 399
  tensors of the 0.1B World checkpoint read bit-identical to `torch.load`.
  Gate: `tests/test_pth_unpickler.py`.
- **World vocabulary is parsed with `ast.literal_eval`**, not `eval`: a
  vocabulary line with a call is refused instead of executed. The table of
  65 529 tokens is byte-identical. Gate: `tests/test_world_vocab_parse.py`.

### Fixed

- **`pretrain()` steps on `RWKV7X070`**: the training step took
  `mx.value_and_grad` over the whole module and failed on the first step for
  a model with a non-array field (the x070 rank table); it now uses
  `nn.value_and_grad`. Steps on `RWKV7` are bit-identical (loss, norm and all
  parameters after 3 steps, `grad_accum` 1 and 2).
- `.pth` reader: a rank-0 tensor is read with shape `()`, not `(1,)`.
- `rwkv_metal.__version__` matches `pyproject.toml` and this file
  (`tests/test_version.py`).
- The backward-kernel gate runs as a script and `pytest tests/` no longer fails
  on collection.

### Added

- **WKV inference kernel with the length as an input** (opt-in:
  `WKV_INFER_SEQ=1` / `wkv7.INFER_SEQ = True`): one kernel per head count
  instead of one per prompt length, bit-identical output; saves ~50 ms of
  shader compilation on each new length, costs about 1 % of the kernel at
  T ~ 512. Off by default. Gate: `tests/test_wkv7_infer_seq.py`.

### Changed

- **`pretrain()` trains the official x070 architecture** (`PretrainConfig.arch`,
  default `"x070"`): `RWKV7X070` initialised by the new `init_x070()` — a port of
  the official RWKV-7 x070 initialisation (per-channel decay bias `w0` and its
  depth curve, token-shift curves, zero `o_proj` / `cmix.value`, LoRA `A = 0`,
  orthogonal `B` ×0.1 and head), bit-identical to SwiftRWKV `X070Init`
  (`tests/ref/x070_init_swift_sha256.json`). Before, `pretrain()` trained the
  simplified `RWKV7` (no `w0`, LayerNorm `ln_x`, rank 64), which official tooling
  does not read; it stays as `arch="simple"` for checkpoints trained up to 0.4.0.
  Resuming a checkpoint of the other architecture is refused with the right
  `arch` in the message. CLI: `--arch`, `--init_seed`. Gate:
  `tests/test_x070_init.py` (16 mutation caps).

## 0.4.0

### Added

- **Weight streaming for block-by-block training** (`model/weight_stream.py`,
  opt-in): `load_streaming(path, dtype)` builds the model from a dense
  `.safetensors` lazily, and the block-by-block paths (`lora/sequential.py`)
  release a block's weights after that block, the embedding table after the
  stem and the head after the loss; trainable parameters are never touched.
  Numbers are bit-identical to the in-memory model. g1j 1.5B bf16 state-tuning,
  T 320: peak footprint 3.8 -> 0.95 GB at +9...18 % step time. A `.rwkvq` base
  is not streamed. Port of SwiftRWKV `loadStreaming`. Gate:
  `tests/test_weight_stream.py` (9 mutation caps).
- **`rwkv_metal.stats.paired`** — one paired bootstrap for quality comparisons
  instead of one-off scripts: `paired_bootstrap(a, b, units="items" |
  "seed_item", level, seed)` returns the mean per-item difference, a percentile
  interval and significance; `reciprocal_ranks`, `load_per_row` (per-row
  reports of `embed-run` / `gen-run`), `compare_table`; CLI
  `python -m rwkv_metal.stats.paired --a ... --b ... [--ranks]`. numpy only.
  Gate: `tests/test_paired_stats.py` (12 mutation caps).
- **Reranker caches know the attached initial state**: `DocIndex.initial_state`
  and `StateCache.initial_state` (in `.idx.npz`; a file without the key reads as
  `none`) hold `initial_state_fingerprint` — `none` without a state or with an
  all-zero one, otherwise sha256 over the three tensors in fp32, bit for bit
  SwiftRWKV `StateFile.stateFingerprint`. `score_indexed`, cache reuse in
  `run_reranker` and `train_reranker` on a held-out cache refuse a different
  state. Gate: `tests/test_reranker_state_contract.py` (11 mutation caps).
- **Training the top layers over a quantized base** (`lora/top_layers.py`):
  `prepare_top_layers(base, n)` unpacks the projections of the top `n` blocks of
  a `.rwkvq` base into dense fp32 `nn.Linear`, freezes the rest and trains those
  blocks and `ln_out`; the bottom stays compressed. Port of SwiftRWKV
  `.topLayers(N)`. Gate: `tests/test_top_layers.py` (9 mutation caps).
- **Memory levers of the block-by-block backward, ported from SwiftRWKV**:
  `EmbedTrainConfig.body_chunk_tokens` (2048 — rows of a group go through the
  body in pieces) and `trace_stride` (keep every N-th block input, recompute the
  rest; bit-identical gradient); `lora.sequential.value_and_grad(trace_stride=)`.
- **Held-out embedding evaluation by blocks**: batches filled by rows and by
  tokens (`EVALUATION_BATCH_TOKENS`, 4096), body evaluated block by block — bit
  for bit `model.embed`, without one lazy graph over all layers.

- Extra `rwkvq` (`pip install "rwkv-metal[rwkvq]"`): `rwkv-quant>=0.3.0`, needed
  for `.rwkvq` bases (current presets need its `SymQuantLinear.from_interleaved`).

### Changed

- **Types during state-tuning on a dense base** (`StateTuneConfig`):
  `cast_wkv_output=True` by default (the WKV output in the compute type, as in
  the official implementation) and `cast_projection_input=False`
  (`rwkv7_x070.CAST_DENSE_INPUT`: dense projections multiply in the weight's
  type). `state_tune` sets the module flags for the run and restores them. g1j
  1.5B bf16, T 320, block by block: 1.720 s per step uncast, 1.442 s with the
  projection cast, 1.270 s with the WKV-output cast; the trained state's
  held-out loss does not see the difference (0.4B, 3 seeds, −0.007
  [−0.019; +0.005] against fp32). Gate: `tests/test_state_cast.py` (13 mutation
  caps). See `docs/state-tuning.md`.
- **Mutation gates count a broken mutation as broken, not caught**: in the five
  gates with `--mutations` (`reranker_state_contract`, `state_tuning`,
  `weight_stream`, `state_cast`, `top_layers`) the target substring was checked
  inside the child process, so a missing or non-unique substring crashed it and
  read as caught. Substrings are now checked before the run, and a broken
  mutation fails it (none of the 64 is broken).
- **`loss_chunk_tokens` is a budget for the whole batch**, not per row
  (`LoRAConfig`, `StateTuneConfig`): a head piece is `[B · positions, V]` in
  fp32, and per-row pieces let the head hold the step's peak as the batch grew.
  The numbers change only in summation order.

- **State-tuning and pluggable initial states** (`model/initial_state.py`,
  `lora/state_tune.py`; `docs/state-tuning.md`). The whole base is frozen and
  only the initial state is trained -- by default the WKV matrix `[H, S, S]` per
  layer, as in RWKV-PEFT (0.1B: 0.59 M numbers, 0.4B: 1.57 M, 1.5B: 3.15 M);
  `train=` adds the token-shift vectors. A trained state and a state folded
  from a prompt are one object (`RWKVState`, batch 1): `attach_state(model,
  state)` makes every pass start from it wherever the caller passed no state of
  its own, so "trained -> system prompt -> cache" is plain continuation
  (`fold_prompt`). The state of a layer is a parameter of its block
  (`blocks.N.state0.wkv`), so training runs backward block by block with one
  block in memory -- LM (`state_tune`) and embedder (`prepare_state_tuning` +
  `finetune_embedding`), over a dense base and over `.rwkvq`; the gradient is
  bit-for-bit `nn.value_and_grad` over the whole graph. An attached zero state
  changes nothing bit-for-bit. The state lives in its own safetensors file
  (`save_state` / `load_state`) with the architecture contract and a
  **fingerprint of the base** (`base_fingerprint`: sha256 over the small tensors
  and one row of two projections, through bf16; rows of compressed projections through fp16): a different architecture is
  always refused, a different base raises `StateBaseMismatch` unless
  `allow_other_base=True`. A dense model, its `reduction` and its `compression`
  are three different bases. Gate: `tests/test_state_tuning.py` (21 mutation
  caps, `--mutations`); `tests/test_embedding_sequential.py` gained the
  state-and-head cases.
- **`load_pretrained()` reads `.rwkvq`.** It returns the quantized model with
  no adapters (`lora.load_rwkvq_model(path, rank=0)`), frozen. Inference,
  `Embedder` / `EmbeddingModel`, `Reranker` and the `--model` tools therefore
  take a file of either current `rwkv-quant` preset (`reduction` in `sym`,
  `compression` in `sb6`). `load_rwkvq_model(rank=0)` is the same without the
  wrapper.
- **LoRA / QLoRA training backward block by block** (`lora/sequential.py`,
  `LoRAConfig.sequential_backward`, on by default; `loss_chunk_tokens = 256`).
  With `grad_checkpoint` the backward pass is still one lazy graph and MLX picks
  its evaluation order, so recomputed activations of several blocks are alive at
  once. Now each block is evaluated before the next; the gradient is bit-for-bit
  the one `nn.value_and_grad` gives. 1.5B `reduction`, rank 16, batch 1, peak
  physical footprint: T=2048 7.52 -> 4.17 GB at the same step time (10.3 s);
  T=4096 fits (5.58 GB, 20.3 s). Models with trainable parameters outside the
  blocks take the ordinary path. Gate: `tests/test_sequential_backward.py`.
- **Embedding training backward block by block** (`embedding/sequential.py`,
  `EmbedTrainConfig.sequential_backward`, on by default). `nn.value_and_grad`
  over the whole graph keeps the activations of every layer of every group
  (anchors, positives, negatives) until the backward pass ends. Now each group
  runs forward without a gradient, the loss and everything above the body
  (`ln_out`, pooling, head) is differentiated against the last block's outputs
  of all groups at once -- the loss still sees the whole batch -- and the blocks
  go top-down, group by group, each evaluated before the next. Any trainable
  set: head only, top layers, the whole base (`emb` / `ln0` below the blocks
  included), LoRA, QLoRA over `.rwkvq`. Any `compute_loss` that reaches the
  model through `model.embed(...)` only (retrieval, STS, pairs, classification
  as shipped). Gradient vs `nn.value_and_grad`: bit-for-bit for one group,
  1.7e-7 for a triplet in fp32, the bf16 lattice where parameters are bf16.
  0.1B, 8 triplets x 256 tokens, step / peak physical footprint, against
  `grad_checkpoint`: LoRA rank 16 3.68 s / 1.82 GB (was 3.45 s / 4.20 GB),
  QLoRA `reduction` 3.69 s / 1.85 GB (was 3.86 s / 4.12 GB), full base
  4.46 s / 4.37 GB (was 12.6 GB, swapping on a 16 GB machine). Not used under
  GradCache. Gate: `tests/test_embedding_sequential.py`, 13 mutation checks.
  The body shared with the LoRA path lives in `lora/sequential.py`
  (`forward_trace`, `backward_blocks`).
- `lora.dense_weight()` / `dense_parameters()`: the dense weight of a linear
  layer over any base (`nn.Linear`, `nn.QuantizedLinear`, `LoRALinear`, every
  `.rwkvq` backend), bit-identical to `rwkv_quant.formats.codec`.

### Removed

- `EMBEDDING_HANDOFF.md`, `rwkv-metal.md`, `NEXT_SESSION.md` — working notes
  that went out of date; `README.md` and `docs/` are the description.

### Fixed

- **Reranker head over a quantized or LoRA-wrapped base started with random
  projections.** `init_from_base` copied parameters by name, and such a base
  has no `weight` under r/k/v/o and the FFN; the misses were silent. It now
  copies dequantized (plus adapter) weights and raises if anything is missing.
- **`merge_lora()` over a quantized base** added the delta to the packed codes
  of `nn.QuantizedLinear` and failed on `.rwkvq` bases. Merged projections now
  become dense `nn.Linear`; layers without adapters stay quantized and frozen.
- **The `export_mlx` sidecar route failed on current presets**: the dense
  target was rejected and `reduction`'s `sym` tensors were not built.
  `load_lora_rwkvq_model(pth, sidecar)` now matches `(pth, .rwkvq)` bit for bit
  on both presets (needs `SymQuantLinear.from_interleaved` from `rwkv-quant`).
- `RwkvqNativeLinear` keeps scale / bias in fp16 wherever that leaves the
  weights unchanged (134 of 144 tensors on 1.5B `compression`): -139 MiB
  active memory, outputs and gradients bit-identical.
- Current `rwkv-quant` preset files open for QLoRA: the target stored dense
  (layer 0 output projection) gets a frozen dense base.
- Low-rank branch ranks come from the checkpoint shapes, so `rwkv7-g1d-0.4b`
  (g rank 128, formula 160) opens from `.pth` and `.rwkvq`.
- Loading a `.rwkvq` QLoRA base no longer keeps host and cache memory it no
  longer needs (1.5B `compression`: footprint 5.4 -> 1.7 GB, load peak
  5.6 -> 3.3 GB).

### Changed

- **Dense parameters of a `.rwkvq` model load as fp16** (embeddings, norms,
  mixes, low-rank branches; were bf16). Same memory and step time; KL to the
  original checkpoint -4.0% (0.1B) and -5.2% (1.5B) on `reduction`, adapter
  gradient error vs an fp32 reference 2.8e-2 -> 1.2e-2 (1.5B). `param_dtype=`
  / `RWKVQ_PARAM_DTYPE=bf16` restores the previous outputs bit for bit.
- The quantized base is dequantized and multiplied in fp16 (the `rwkv-quant`
  norm), backward in bf16: KL to the original checkpoint -5.4% (0.1B) and
  -9.8% (1.5B) on `reduction`, +1.4% step time. `RWKVQ_BASE_DTYPE=bf16`
  restores the previous behaviour.

Gates: `tests/test_rwkvq_downstream.py`, `test_param_dtype.py`,
`test_native_scale_fp16.py`, `test_sidecar_presets.py`, `test_rwkvq_dense_target.py`,
`test_base_dtype.py`, `test_load_memory.py`, `test_ranks_from_shapes.py`.

## 0.3.2

### Fixed

- **LoRA orientation on the `.rwkvq` path** (`rwkv_metal/model/convert.py`).
  `convert()` transposed all eight low-rank matrices of a layer
  unconditionally. That is correct for a raw world checkpoint, which stores
  `w/a/v/g{1,2}` as `[in, out]`, but wrong for a `.rwkvq` written after
  2026-08-28: those quantize LoRA along the reduction axis and store
  `[out, in]` already, recording the fact per tensor in the manifest. Loading
  such a file aborted on the weight-composition check --
  `w_lora_A (2048, 96) against (96, 2048)` -- on every LoRA key of every layer.

  Orientation is now passed into `convert()` as data: `transposed={key: bool}`,
  built from `codec.is_transposed()`. The default `None` means "all raw", which
  is the previous behaviour and the only option for the `.pth` path.

  Verified on 1.5B as a 2x2 (both layouts x before/after the fix): the old
  layout stays green and unchanged (798 parameters, 459 identical, 323 within
  quantization error, none outside), the new layout goes from aborting to those
  same numbers. Decode, perplexity and a 40-step QLoRA run were re-measured on
  both layouts, one instrument each, and show no regression.

## 0.3.1

A dtype leak in the residual stream, found while porting to Swift and measured
on both sides.

### Added

- **`CAST_WKV_OUTPUT`** (`rwkv_metal.model.rwkv7_x070`, module flag, **off by
  default**). The WKV kernel computes its recurrence in float32 — it has to —
  but it also *returns* float32 into the residual stream, from layer 0 onward.
  Weights are bfloat16, so every matmul below that point promotes the whole
  weight matrix to float32. The flag casts the kernel's **output** back to the
  block's input dtype; `h_out` stays float32, so the recurrence is untouched.

  Measured on 0.1B, A/B interleaved in one process, swap unmoved: decode
  **15.81 → 5.69 ms/token (2.78×)**, perplexity **18.2512 → 18.2691
  (+0.098%)** on a mixed-domain Russian/Serbian/English corpus.

  On 1.5B (24 layers) the perplexity cost is **+0.018%** — it *falls* with
  depth rather than rising, which is the opposite of what was expected. The
  1.5B timing is not quoted: 3 GB of weights on a 16 GB machine put the run
  into swap, and the spread (190–216 ms) makes the number meaningless.

  Off by default because this repository is the parity reference for
  [SwiftRWKV](https://github.com/RafaelUI/SwiftRWKV), where the same flag
  exists and is also off. Turning it on is a decision to move the numbers on
  both sides at once.

- **`tests/dev_wkv_cast_ab.py`** — the A/B harness for the flag, with
  `speed | ppl | both` modes. The modes are separate on purpose: the
  perplexity pass holds `[T, 65536]` float32 logits (134 MB per chunk at
  T=512) and pushes a 1.5B run into swap. Swap does not affect perplexity —
  it is a deterministic number — but it invalidates any timing taken in the
  same process.

- **`NEXT_SESSION.md`** — working notes on the above: what is measured, under
  what conditions, and what is left.

## 0.3.0

Recurrent state becomes a first-class object, and a reranker is built on top of
it.

### Added

- **`rwkv_metal.reranker`** — a cross-encoder that scores `(query, document)`
  pairs by reading the base model's recurrent state instead of per-token
  activations. Frozen base, small trainable head (one or more RWKV blocks over a
  learnable probe token), listwise or pointwise loss, held-out evaluation.
  Measured on a 0.1B World base and LitRetrieval: MRR 0.222 (random) → 0.491
  (raw embedder on the same base) → 0.975 (reranker); against *mined* hard
  negatives, pairwise accuracy 0.493 → 0.953. See
  [`docs/reranker.md`](docs/reranker.md).
- **State API on the model.** `body(idx, state=…, mask=…, end_idx=…,
  return_state=True)` and `states(...)` on both architectures, with `RWKVState`
  carrying the WKV matrix plus the token-shift inputs of `tmix` and `cmix`.
  Enables streaming decode at constant cost per token, prefix caching, and
  ragged batches.
- **Exact right-padding.** Padded positions are made neutral for the recurrence
  (`w←1, k←0, b←0`), so a row's state freezes at its last real token and does not
  depend on padding or on batch neighbours. Previously this required left
  padding and accepted the contamination.
- **Kernel: stateful entry points.** `wkv7_train_with_state(..., h_in)`
  (differentiable through `h_in`) and `wkv7_step(...)` for a single token in
  plain MLX ops — the checkpoint kernel needs `T` divisible by 16, so one token
  would otherwise cost sixteen.
- **Document index for reranking.** `build_index` / `score_indexed` precompute
  the `Instruct + Document` prefix state; each later query then costs only its
  own tokens — 73 ms → 3.5 ms per pair on 0.1B.
- **State cache for training.** With a frozen base, pair encoding is a fixed
  function, so it runs once (`encode_pairs`) and training reads from a
  memory-mapped fp16 cache. An epoch over tens of thousands of pairs takes
  seconds, which makes multi-seed ablations practical.
- **Tools**: `tools/run_reranker.py` (full run + baselines + report),
  `tools/ablate_reranker.py` (multi-seed ablations on an existing cache),
  `tools/bench_reranker.py` (speed and memory, measured via system RSS and swap
  counters), `tools/test_reranker_smoke.py`, `tests/test_wkv7_state.py`.

### Fixed

- **Future-information leak in `RWKV7`** (the from-scratch pretraining
  architecture). It carried token-shift *between* blocks, so block `i+1`
  received block `i`'s last output — a future token relative to position 0.
  The perturbation moves forward one position per layer, so it touched roughly
  the first `n_layer` positions of the window (measured on 6 layers at ctx 512:
  `max|Δh|` 0.209 at position 0, under 0.007 after, nothing past position 9); a
  400-step from-scratch A/B came out within single-run noise. It mattered
  because training and inference disagreed and because continuation from a saved
  state could not be defined. Both architectures now zero-pad token-shift per
  block and both are causal. `RWKV7(cfg, legacy_token_shift=True)` /
  `PretrainConfig(legacy_token_shift=True)` reproduces the old behaviour for
  checkpoints trained before the fix.
- **Reranker head no longer trains in bf16.** It inherited the base's dtype when
  initialised from it; now fp32 by default (`head_dtype`).

### Changed

- `mx.compile` on the reranker head: training step 49.1 → 34.5 ms, head forward
  on 256 pairs 13.4 → 7.1 ms. Not applied to the base forward, which is not
  dispatch-bound (10.6 → 9.9 ms per token).
- Ranking metrics use average tie-breaking, so an untrained head reports
  `2/(C+1)` — random guessing — instead of a perfect 1.0.

### Notes

- Reranker checkpoints store their configuration and text contract (layers,
  probe count, template order, truncation, instruction) in safetensors metadata,
  and `load_head` refuses a mismatch. A head trained on layer 5 and one trained
  on layer 11 have identical tensor shapes, so this would otherwise fail
  silently.
- Measure memory with the system, not `mx.get_peak_memory()`: the latter reports
  the MLX pool only. On the reference run it showed 2.29 GB against an actual
  process RSS of 3.98 GB.

## 0.2.0 and earlier

See the git history.
