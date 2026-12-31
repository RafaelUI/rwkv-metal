# State-tuning and pluggable initial states

RWKV is an RNN: a sequence does not have to start from zeros. `rwkv-metal`
treats the starting state as a pluggable object — trained (state-tuning), folded
from a prompt, or one on top of the other — kept in its own small file.

Code: `rwkv_metal/model/initial_state.py`, `rwkv_metal/lora/state_tune.py`.
Gate: `tests/test_state_tuning.py` (`--mutations` runs its 22 mutation caps).

## One object

A trained state and a state after a prompt are the same thing, an `RWKVState`
with batch 1:

| tensor | shape | |
|---|---|---|
| `wkv` | `[L, 1, H, S, S]` | WKV recurrence matrix, always fp32 |
| `tmix_shift` | `[L, 1, 1, D]` | token-shift input of tmix |
| `cmix_shift` | `[L, 1, 1, D]` | token-shift input of cmix |

State-tuning trains only `wkv` by default (as RWKV-PEFT does); the shifts stay
zero. A folded prompt fills all three. The file always holds all three, so a
consumer never needs to know where the state came from.

| model | `wkv` numbers | both shifts |
|---|---|---|
| 0.1B (12 layers, D 768) | 589,824 | 18,432 |
| 0.4B (24, 1024) | 1,572,864 | 49,152 |
| 1.5B (24, 2048) | 3,145,728 | 98,304 |

## Attaching

```python
from rwkv_metal import attach_state, detach_state, fold_prompt, load_state

state, meta = load_state("task.state.safetensors", model)   # checks the base
attach_state(model, state)

model.body(idx)                    # starts from the attached state
cached = fold_prompt(model, ids)   # attached -> run the prompt -> cache
model.body(idx, state=cached.repeat(B).astype(dtype))   # explicit state wins
detach_state(model)
```

`attach_state` puts a `state0` submodule into every block. A block takes `h_in`
and the shifts from it only where the caller passed none, so "trained -> system
prompt -> cache" is ordinary continuation and has no code of its own. The
`[1, ...]` state is broadcast to the batch inside the block. An attached zero
state changes nothing: the output is bit-for-bit the same.

The embedder and the reranker use the same call on their base
(`attach_state(embedding_model.base, state)`): a trained state replaces the
`Instruct: ...` line of the task and costs no tokens per text.

## Training

```python
from rwkv_metal.lora import StateTuneConfig, state_tune

res = state_tune(model, batches,                       # (x, y) token ids [B, T]
                 StateTuneConfig(max_steps=500, state_path="task.state.safetensors"))
```

The whole base is frozen. `state0.wkv` is a parameter of its block, so the step
runs backward block by block (`lora/sequential.py`) with one block in memory,
and the gradient is bit-for-bit the one `nn.value_and_grad` gives over the
whole graph. The state enters every layer from layer 0 up, so the gradient goes
through the full depth: a step costs about as much as adapters on all layers.

- `train=("wkv", "tmix_shift", "cmix_shift")` also trains the shifts.
- `init=` starts from a given state, e.g. a folded prompt.
- Learning rate: the default (3e-4 -> 3e-5, cosine) is measured, not borrowed.
  The 1 -> 0.01 schedule usually quoted for state-tuning destroys the model
  here: g1d 0.1B on Russian prose, 100 steps of 4 x 256, held-out loss 3.228
  without a state -- 3.374 at lr 1e-2, 3.307 at 3e-3, 3.197 at 1e-3, 3.176 at
  3e-4. Adam moves every one of the state's numbers by about `lr` per step.
- Works over a dense base and over `.rwkvq` (`load_rwkvq_model(path, rank=0)`).

For embedding training call `prepare_state_tuning(model.base)` and run
`finetune_embedding` as usual: the trainable set is then the state and the
pooling head, and `embedding/sequential.py` takes it block by block. Save the
state with `save_state(path, attached_state(model.base), model.base)`.

### What it buys (measured)

Language modelling, Russian prose (held-out windows of 256 tokens, 300 steps of
4 x 256, lr 3e-4, three seeds; paired bootstrap over windows):

| base | loss without state | with state | change |
|---|---|---|---|
| 0.1B dense (g1d) | 3.221 | 3.155 | −0.066 [−0.073; −0.060] |
| 0.1B `reduction` | 3.224 | 3.157 | −0.066 [−0.073; −0.060] |
| 0.1B `compression` | 3.251 | 3.179 | −0.072 [−0.078; −0.065] |
| 0.4B dense | 2.946 | 2.895 | −0.051 [−0.059; −0.043] |
| 0.4B `reduction` | 2.947 | 2.897 | −0.050 [−0.058; −0.042] |
| 0.4B `compression` | 2.965 | 2.925 | −0.040 [−0.056; −0.016] |

- A compressed base gains as much as the dense one.
- **A state moves between bases almost for free.** Trained on one of the three
  0.1B bases and attached to another (`allow_other_base=True`), it is
  0.000…0.004 worse than a state trained on the target itself, i.e. keeps
  94…100% of the gain (0.4B: −0.008…+0.012). The refusal on a different base is therefore stricter
  than quality requires between a model and its own quantized files; it is
  kept so that a state is never silently used on an unrelated model.
- **The learning rate matters more than anything else.** The 1 -> 0.01 schedule
  often quoted for state-tuning destroys the model here (held-out loss 3.228 ->
  3.374 at 1e-2 after 100 steps); 3e-4 is the measured default.

**As an embedder, from a language-model checkpoint** (state and pooling head
trained, 0.1B, 200 steps, state lr 1e-3, MRR over 300 queries with a pool of
600; seeds 0 / 1 / 2: dense 0.627 / **0.020** / 0.736, `reduction` 0.468 / 0.414 /
0.616, `compression` 0.538 / 0.513 / 0.423): 0.42…0.74 on eight runs of nine, comparable to training the top 2 layers (0.46) with 24
times fewer trainable numbers, well below the top 4 or 6 layers (0.76 / 0.78).
It is unstable: one run of nine diverged (MRR 0.02, as before training), and
the useful step size is narrow (state lr 1e-3: 0.63; 3e-4: 0.25; 1e-2 and
above: nothing learnt). Prefer top-layer training for a new embedder; a state is
better suited to adapting one that already works.

**In place of the instruction line**, on top of a trained embedder (0.1B, top 4
layers trained with `Instruct: … Query: …` queries; then the instruction — 17.8
tokens per query — is removed and only the state is trained, lr 1e-4; control:
the same steps training the head instead; three seeds, paired bootstrap):

| base | with instruction | without | without + state | without + head (control) | state − with instruction |
|---|---|---|---|---|---|
| dense | 0.759 | 0.752 | 0.758 | 0.754 | −0.001 [−0.012; +0.010] |
| `reduction` | 0.757 | 0.748 | 0.756 | 0.750 | −0.000 [−0.012; +0.011] |

The state brings quality back to the level with the instruction while every
query gets 17.8 tokens shorter. The loss from dropping the instruction was small
to begin with (−0.007…−0.009): this data has one instruction for all queries,
and the embedder barely relies on it. The state beats the control by
+0.004…+0.007, at the edge of significance. The state was attached to the
model, so it applied to documents too, not only to queries. With several or
long instructions the gain may be larger; that was not measured.

A query-only state was measured in SwiftRWKV (`EmbeddingModel.stateScope =
.queriesOnly`, documents embedded exactly as with no state), `reduction`, three
seeds: 0.752 against 0.756 for the all-texts state and 0.750 for the control —
queries only − all texts −0.004 [−0.010; +0.002], queries only − control +0.003
[−0.004; +0.010]. Restricting the state to queries does not help on this data.
rwkv-metal has no per-text switch of the attached state.

### Cost of a step

Measured in SwiftRWKV, which runs the same backward block by block (embedder,
state and head trained, all three texts of a triplet at full length — the worst
case; tokens/s = 3 · batch · T / step; peak footprint of the whole process; arms
interleaved as separate processes with pauses):

| model | 512 tok, batch 1 | batch 2 | batch 4 | 1024 tok, batch 1 | batch 2 | batch 4 |
|---|---|---|---|---|---|---|
| 0.1B dense | 1583 tok/s, 0.74 GB | 1687, 1.02 | 1721, 1.55 | 1484, 1.01 | 1701, 1.55 | 1699, 1.82 |
| 0.1B `reduction` | 1409, 0.67 | 1706, 0.96 | 1740, 1.57 | 1498, 0.96 | 1711, 1.57 | 1706, 1.84 |
| 0.1B `compression` | 1422, 0.67 | 1706, 0.96 | 1740, 1.57 | 1505, 0.96 | 1716, 1.57 | 1704, 1.85 |
| 0.4B dense | 508, 1.43 | 567, 1.87 | 557, 2.68 | 535, 1.87 | 568, 2.68 | 567, **3.33** |
| 0.4B `reduction` | 537, 1.14 | 585, 1.61 | 566, 2.36 | 551, 1.61 | 577, 2.36 | 577, **3.01** |
| 0.4B `compression` | 537, 1.09 | 586, 1.56 | 572, 2.38 | 552, 1.56 | 583, 2.37 | 581, **3.03** |
| 1.5B `reduction` | 203, 2.91 | | | | | |
| 1.5B `compression` | 204, 2.65 | | | | | |

A state step is 2.5–3 times slower than training the top two layers (the
gradient goes through every layer; 0.1B `reduction`, batch 4 × 512: 1740
against 4267 tok/s) at about the same memory (1.57 against 1.68 GB). 1.5B over a
compressed base fits a 3 GB budget at 1 × 512, where its top layers do not.

**Types on a dense bf16 base (23.10).** The WKV kernel returns fp32; uncast, that
fp32 flows into the residual stream and every `nn.Linear` lifts its bf16 weight to
an fp32 copy on every pass. `StateTuneConfig` sets two module flags for the duration
of `state_tune` and restores them afterwards:

- `cast_wkv_output=True` (**default** since 25.10) — `CAST_WKV_OUTPUT`: the WKV output
  in the compute type, as in the official implementation and mlx-lm.
- `cast_projection_input=False` — `rwkv7_x070.CAST_DENSE_INPUT`: r/k/v/o,
  the channel-mix key and value and the head run their matmul in the weight's type
  and return the input's type (the same rule as the quantized layers' `_matmul_cast`,
  22.08); the residual stream stays fp32.

g1j 1.5B bf16, one sequence of 320 tokens, M4, arms interleaved in one process,
block by block: no cast 1.720 s per step, projection cast 1.442 s, WKV-output
cast **1.270 s**. The WKV-output cast is faster but doubles the state gradient's error
against an all-fp32 pass (measured in SwiftRWKV on 16 windows: 10.5 % against 5.8 %
with the projection cast and 4.9 % uncast, ×1.78 [1.58; 2.00]; in fp16 all three are
0.6–1.6 %). The trained state does not see it: on g1d 0.4B ("Neuron", 300 steps,
3 seeds, held-out teacher answers) the last state's held-out loss differs from an
fp32-trained one by −0.007 to +0.013 across bf16/fp16 and all three casts, so the
default is the fastest, the WKV-output cast. `mx.compile` over the whole
graph adds 5.5 % (1.101 → 1.041 s for the gradient, bit-identical).

**The depth effect of a bf16 stream does not reach state-tuning (01.01).** In
pretraining from scratch a pure bf16 residual stream costs ~+0.007 nats at 24 layers
(see `docs/pretraining.md`). With the base frozen and only the state trained it does
not: 200 steps, T 512, lr 3e-4, Russian prose, held-out works, 3 seeds, held-out loss
read with an fp32 stream — g1d 0.4B `.pth` (bf16 stream) default 2.553–2.566 against
fp32 stream 2.554–2.588 (−0.010 [−0.037; +0.017], the default better on 3/3 seeds) at
604 against 904 ms per step; g1l 1.5B `.rwkvq` (fp16 stream) 2.271–2.274 against
2.271–2.277 (−0.001 [−0.006; +0.005]) at 2764 against 2951 ms. The default stays.
With one learning rate the fp32 stream learns the state faster and can overfit
(0.4B seed 0: training loss 2.82 against 3.11, held-out +0.020). Note that
`rwkv7_x070.RESID_FP32` does nothing here: state-tuning runs the block-by-block
backward, which does not go through `body()`.

### Weight streaming (opt-in)

Block-by-block backward keeps one block's activations in memory, but the weights
of the whole model still sit there. `model/weight_stream.load_streaming(path,
dtype)` builds the model from a dense `.safetensors` (the `convert.save_converted`
format) lazily — `mx.load` reads a tensor only when it is evaluated — and the
block-by-block paths let go of what they read: a block's weights after that block
in the forward and the backward pass, the embedding table after the stem, the head
after the loss. Trainable parameters (the state, adapters) are never touched.

```python
from rwkv_metal.model.weight_stream import load_streaming
model = load_streaming("g1j_1.5b.safetensors", dtype=mx.bfloat16)
res = state_tune(model, batches, StateTuneConfig(max_steps=300))
```

The numbers are those of the same file loaded into memory, bit for bit. g1j 1.5B
bf16, one sequence of 320 tokens, block by block, M4, separate processes, two
rounds, no swap: step 1.601 / 1.470 s in memory, 1.747 / 1.739 s streaming; peak
process footprint 3.79 / 3.82 GB against **0.95 / 0.97 GB**. A whole-graph pass
(`model(x)`) reads every weight and keeps it until `release_all(model)`. A `.rwkvq`
base is not streamed here (SwiftRWKV streams it through a spill file).

## The file

A separate safetensors file: the three tensors in fp32 and metadata —
`format` (`rwkv-state`), `version`, the contract (`n_layer`, `n_embd`, `n_head`,
`head_size`), `kind` (`tuned`, `prompt`, `tuned+prompt`), `trained`, `note`, and
`base_fingerprint`.

A state means something only on the base it was made on; on another base it
gives a plausible but different result. `load_state(path, model)` therefore

- always refuses a different architecture (contract mismatch);
- raises `StateBaseMismatch` on a different base, unless
  `allow_other_base=True`.

`base_fingerprint(model)` is a sha256 over the contract, the small tensors of
the base (norms, token-shift mixes, `k_k` / `k_a` / `r_k`) and row 0 of the dense
weight of two projections (first and last), all cast to bf16 (rows of compressed `.rwkvq`
projections go through fp16, the lattice they live on). The same base
loaded as bf16 and as fp32 gives one fingerprint. A dense model, its
`reduction` file and its `compression` file are three different bases. It is a
fingerprint of the base, not of adapters on top of it. SwiftRWKV computes the
same value, so files move between the two libraries.

## Official state files (RWKV-PEFT)

```python
from rwkv_metal.model.initial_state import attach_state, attached_state
from rwkv_metal.model.official_state import save_official_state, load_official_state

save_official_state("task.pth", attached_state(model))   # blocks.N.att.time_state, bf16
state = load_official_state("rwkv-peft-state.pth", model)
attach_state(model, state)
```

The official file holds one `[H, S, S]` tensor per layer, `blocks.N.att.time_state`,
in the layout `[head, value, key]` — the same as `RWKVState.wkv`, so nothing is
transposed (checked against the official recurrence and against
rwkv_lightning_cuda's loader; `tests/test_official_state.py`, which also has
`torch.load(weights_only=True)` read our file). Torch is not needed to read or
write it. The format carries no token shifts: loading gives zero shifts, and
saving a state with non-zero shifts (a folded prompt) refuses unless
`allow_drop_shifts=True`. It carries no base fingerprint either — check the
base yourself.

**Train with the default decay precision.** Since 0.5.0 the decay `w` is
computed in fp32 inside the kernel, like the official runtimes. Measured on
World 0.1B (3 seeds, held-out windows of 2048): a state trained this way is
0.0011 better than with the old bf16-rounded `w` (state-tuning gains 0.026 on
this data), and a state trained one way loses up to 0.0022 when run the
other way.

## Not done

- No per-text switch of the attached state (a query-only state, as in
  SwiftRWKV's `stateScope`); measured there, it did not help on this data.
- Instructions that differ per query — where a state could gain more than on
  the single-instruction data above — were not measured.
