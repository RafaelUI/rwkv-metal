# LoRA / QLoRA fine-tuning with `rwkv_metal`

This guide covers parameter-efficient fine-tuning of RWKV-7 on Apple Silicon:
adding LoRA adapters, QLoRA (4-bit frozen base), and the high-level `finetune()`
loop that bakes in the validated low-memory recipe.

- [Concepts](#concepts)
- [Quick start](#quick-start)
- [Loading official weights](#loading-official-weights)
- [`add_lora`](#add_lora)
- [QLoRA: 4-bit base (stock)](#qlora-4-bit-base-stock)
- [QLoRA on a quantized `.rwkvq` base (rwkv-quant)](#qlora-on-a-quantized-rwkvq-base-rwkv-quant)
- [`LoRAConfig` and `finetune`](#loraconfig-and-finetune)
- [Saving, loading, merging adapters](#saving-loading-merging-adapters)
- [The validated recipe (why these defaults)](#the-validated-recipe-why-these-defaults)
- [Memory levers](#memory-levers)
- [Full example: LoRA on World 1.5B](#full-example-lora-on-world-15b)

---

## Concepts

LoRA adds small trainable rank-`r` adapters to frozen weight matrices:

```
y = W·x  (frozen)  +  (alpha/r)·B(A(x))     A ∈ R[r×in], B ∈ R[out×r]
```

`B` is initialized to zero, so at the start the adapter is a no-op and the model
output is **identical** to the base — training only nudges it from there.

In `rwkv_metal`, adapters go on the tmix projections `r_proj`, `k_proj`,
`v_proj`, `o_proj` (and optionally cmix `key`/`value`). Gradients for
`r/k/v_proj` flow **through the Metal WKV-7 backward kernel**; `o_proj` is after
WKV. The same engine works for both architectures:

- `RWKV7`      — from-scratch reference,
- `RWKV7X070`  — exact x070 for official World weights.

QLoRA additionally quantizes the frozen base to 4-bit, cutting base memory ~4×.

---

## Quick start

```python
import rwkv_metal as rk
from rwkv_metal.lora import LoRAConfig, finetune

# 1. Build / load a model
model = rk.RWKV7(rk.PretrainConfig(n_layer=12, n_embd=768, vocab_size=21248,
                                   train_data="", val_data="", max_steps=1))
model = rk.init_weights(model)
model.set_dtype("bfloat16")

# 2. Add LoRA adapters (freezes everything else)
model, info = rk.add_lora(model, rank=16, alpha=16.0)
print(f"trainable: {info['trainable_pct']:.3f}%  ({info['trainable_params']/1e6:.2f}M)")

# 3. Fine-tune
def batches():
    while True:
        # yield (x, y) int token-id arrays of shape [B, T]
        yield get_next_batch()

finetune(model, batches(), LoRAConfig(lr=1e-4, max_steps=2000, grad_accum=8))
```

---

## Loading official weights

To fine-tune an official RWKV-7 World checkpoint (`.pth` from BlinkDL):

```python
import rwkv_metal as rk

# torch-free loader: reads the torch zip/pickle directly into MLX (bf16 kept)
model, cfg = rk.load_pretrained("weights/RWKV-x070-World-1.5B.pth")

# World tokenizer (65536-token vocab) — bundled with the package
tok = rk.WorldTokenizer()
ids = tok.encode("User: Привет\n\nAssistant:")
```

`load_pretrained` infers `n_layer / D / H / S / vocab` from the checkpoint,
builds an `RWKV7X070`, converts the official tensor names/layout, and verifies
the mapping is clean (it returns `(None, cfg)` and prints diagnostics if any key
is missing/extra/mis-shaped, so problems fail loudly rather than silently).

> The from-scratch tokenizer (your own BPE) and the World tokenizer are **not**
> interchangeable. Use `WorldTokenizer` only with official x070 weights.

---

## `add_lora`

```python
model, info = rk.add_lora(
    model,
    rank          = 16,                 # adapter rank
    alpha         = 16.0,               # scale = alpha / rank
    dropout       = 0.0,
    tmix_targets  = ("r_proj", "k_proj", "v_proj", "o_proj"),
    cmix_targets  = (),                 # e.g. ("key", "value") to also adapt the FFN
    quantize_base = 0,                  # 0 = bf16 base; 4 or 8 = QLoRA
    q_group_size  = 64,
    layers        = None,               # None = all blocks; e.g. range(12, 24) = top half
)
```

`info` contains:

| key | meaning |
|---|---|
| `total_params` | all parameters |
| `trainable_params` | adapter parameters only |
| `trainable_pct` | percentage trainable |
| `num_adapters` | number of wrapped projections |
| `wrapped_per_block` | which projections got adapters |

After `add_lora`, the base is frozen and only adapters are trainable. **You must
train with `nn.value_and_grad` (not `mx.value_and_grad`)** so freezing is
respected — `finetune()` does this for you.

### Choosing `layers`

Restricting adapters to the top layers is a strong speed lever: MLX prunes the
backward pass below the lowest adapter. On a 1.5B base (measured):

| layers | speed | peak |
|---|---|---|
| all 24 | 168 tok/s | 4.07 GB |
| top 12 | 250 tok/s (+49%) | 3.40 GB |
| top 6  | 337 tok/s (+100%) | 3.18 GB |
| top 3  | 404 tok/s (+140%) | 3.22 GB |

Fewer trainable layers = smaller backward = faster. Quality trades off with
capacity, so `range(12, 24)` (top half) is a good balance.

---

## QLoRA: 4-bit base (stock)

Quantizing the frozen base to 4-bit is the **main memory lever** for large
models. The recipe quantizes only the *big* frozen matrices and leaves the small
low-rank matrices in bf16 (their ranks aren't multiples of `group_size`, and
quantizing them hurts the in-context dynamics).

```python
import rwkv_metal as rk
from rwkv_metal.lora import quantize_base_model

model, cfg = rk.load_pretrained("weights/RWKV-x070-World-1.5B.pth")

# 1. Quantize the big frozen matrices: cmix.key/value, head, emb
quantize_base_model(model, bits=4)            # group_size=64 by default

# 2. Add LoRA; quantize_base=4 also quantizes the r/k/v/o_proj targets
model, info = rk.add_lora(model, rank=16, alpha=16.0,
                          quantize_base=4, layers=range(12, 24))
```

Effect on a World 1.5B base (measured): quantizing the whole base brings active
memory from ~2.48 GB down to ~0.89 GB (peak ~4.07 GB), at about −9% speed from
dequantization. This is what lets a 1.5B fine-tune fit comfortably in 16 GB.

> Note for x070: do **not** blanket-quantize every `nn.Linear`. The internal
> low-rank matrices (`w/a/g/v` with ranks like 96/256/64/32) are not multiples of
> `group_size` and will fail/degrade. `quantize_base_model` targets only the big
> ones (`cmix.key/value`, `head`, `emb`) on purpose.

> This is the generic path: `mlx.nn.quantize` with a uniform bit width and
> group size, no RWKV-7-specific calibration. It's the simplest option (no
> second repo, no extra files) and a reasonable default. For a pretrained base
> where you want the best size/quality tradeoff, see the next section.

---

## QLoRA on a quantized `.rwkvq` base (rwkv-quant)

[`rwkv-quant`](https://github.com/RafaelUI/rwkv-quant) is a companion
project that calibrates RWKV-7-specific quantization (per-group bit widths,
outlier handling) instead of quantizing every matrix uniformly, and ships two
presets tuned by direct perplexity measurement:

| Preset | Layout | Size vs bf16 | Δppl vs bf16 (held-out text, 0.1B → 2.9B) | Use for |
|---|---|---|---|---|
| `reduction` | `sym` (6/8-bit, blocks of 16) | 2.0–2.15x smaller | +0.47% → +0.09% | QLoRA / embedding / reranker base — near-lossless |
| `compression` | `sb6` (4/5/6-bit, blocks of 32) | 2.8–3.1x smaller | +2.77% → +1.32% | Smaller footprint, small but real quality cost |

Numbers are `rwkv-quant`'s Results table (2026-10, files written by `quantize()`
with its defaults, GPTQ included); see its README for the method.

`reduction` is the validated default for QLoRA: it's specifically calibrated
so the base itself contributes negligible error before you even start
training adapters on top of it. `compression` loads and trains through the
`sb6` path (`native=` below), and both presets' files are covered by the
loader gates, but training *quality* over many steps on a `compression` base
has not been measured.

Besides QLoRA, the same file serves inference, embeddings and the reranker:
`rk.load_pretrained("model.rwkvq")` returns the quantized model without
adapters (see [`inference.md`](./inference.md#quantized-inference-rwkvq)).

Which layer kind holds each tensor follows the file: `sym` tensors (all of
`reduction`'s projections, FFN and head) use a dedicated kernel, `sb6` tensors
(`compression`) use the backend chosen by `native=`, and tensors the file
stores dense (layer 0's output projection in both presets) a plain frozen dense
layer.

This is a two-repo pipeline: `rwkv-quant` produces and exports the quantized
weights (needs torch), `rwkv-metal` trains against them (does not need torch).

### 1. Quantize + export (in `rwkv-quant`)

```bash
cd rwkv-quant
python -c "
from rwkv_quant.api import quantize
quantize('weights/RWKV-x070-World-1.5B.pth', '/tmp/world15b.rwkvq',
         preset='reduction', tokenizer='rwkv_vocab_v20230424.txt')
"
# optional, see below
python -m rwkv_quant.formats.export_mlx /tmp/world15b.rwkvq /tmp/world15b.rwkvq_mlx
```

**The sidecar is now optional.** It used to be mandatory because `.rwkvq` was a
torch pickle and the loader layout (K3 interleave) could only be built with
torch. Neither holds any more: `.rwkvq` is a safetensors container, and
`rwkv_quant.formats.codec` reads it and builds the interleave in pure numpy —
so `rwkv-metal` takes the `.rwkvq` directly and stays torch-free. `export_mlx`
survives as a *cache*: it saves building the interleave at load time, at the
cost of a second file and about +45 MB on 2.9B. Both paths are checked to give
bit-identical weights (`tests/dev_rwkvq_direct.py`).

### 2. QLoRA against the quantized base (in `rwkv-metal`)

```python
import rwkv_metal as rk
from rwkv_metal.lora import LoRAConfig, finetune

# One file, nothing else:
model, cfg, info = rk.lora.load_rwkvq_model(
    "/tmp/world15b.rwkvq",
    rank=16, alpha=32.0,
    layers=range(12, 24),                 # same speed lever as stock QLoRA
)
```

Targets that the file stores dense are fine: both `rwkv-quant` presets keep the
layer-0 output projection in bf16, and the loader wraps such a tensor in a plain
frozen dense base with the adapter on top (`tests/test_rwkvq_dense_target.py`).

**Precision of the frozen base.** Dequantised weights are rounded to fp16 and the
base matmul runs in fp16 (the `rwkv-quant` norm; bf16 has 7 mantissa bits, fp16
has 10, at the same two bytes). The backward pass through the base runs in bf16
through a custom VJP, because fp16 end to end loses small cotangents. Measured on
the `reduction` preset, KL to the original checkpoint: −5.4% at 0.1B and −9.8% at
1.5B against the previous bf16 base; adapter gradients are closer to the uncast
reference (relative L2 1.4e-2 vs 2.5e-2 at 1.5B). Cost on a 1.5B training step at
T=512: +1.4% time, +56 MB peak. `RWKVQ_BASE_DTYPE=bf16` (or
`rwkvq_linear.BASE_DTYPE = mx.bfloat16`) restores the previous behaviour;
`RWKVQ_BWD_DTYPE=fp32|bf16|same` selects the backward type. Gate:
`tests/test_base_dtype.py`.

**Precision of the rest of the model.** Everything the file does not keep
quantized — embeddings, norms, token-shift mixes, the low-rank branches — is
loaded as fp16 since 2026-10-08 (`param_dtype=` of `load_rwkvq_model` /
`load_pretrained`, or `RWKVQ_PARAM_DTYPE=fp16|bf16|fp32`). It used to be bf16,
which set the precision of every computation outside the quantized layers.
fp16 has the same size and three more mantissa bits, and the file's values are
exact in it. Measured on held-out text against the original checkpoint in fp32
(`tests/_sess/probe_param_dtype_load_0810.py`):

| | KL, fp16 vs bf16 | adapter-gradient error vs fp32 reference, bf16 → fp16 |
|---|---|---|
| 0.1B `reduction` | −4.0% [−5.3; −2.5] | 3.2e-2 → 9.3e-3 |
| 1.5B `reduction` | −5.2% [−8.7; −2.2] | 2.8e-2 → 1.2e-2 |
| 1.5B `compression` | −0.4% [−2.5; +1.1] (not significant) | 2.7e-2 → 4.0e-3 |

fp32 is no better than fp16 here and costs +350 MB at 1.5B. With fp16 the 1.5B
training step (T=512) takes the same time (−1.1% `reduction`, −0.1%
`compression`, A/B in one process) and the same peak memory as with bf16. On 2.9B fp16 gives finite logits and gradients and agrees with bf16 to
KL 5e-5 (no overflow); 7.2B and larger were not checked. `param_dtype="bf16"`
reproduces the previous outputs bit for bit. Gate: `tests/test_param_dtype.py`.

The `.pth` used to be required alongside the quantized file, for the tensors a
sidecar never carried: normalisations, token-shift multipliers, the low-rank
lora branches, embeddings. On 2.9B that is 5.9 GB fetched and read to obtain
about 2% of the tensors. Since the export became complete, `.rwkvq` holds all
of them and `load_rwkvq_model` needs nothing else.

What it costs is measured rather than assumed: those branches now arrive
dequantised, which moves the frozen base by **+0.118% ppl at 1.5B and +0.145%
at 2.9B**, two thirds of it from `g_lora`
(`rwkv-quant/tests/ablate_qlora_lora_source.py`). If that matters for your run,
quantise with `g_lora=16` — or keep using the two-file entry point below, which
is unchanged:

```python
model, cfg, info = rk.lora.load_lora_rwkvq_model(
    "weights/RWKV-x070-World-1.5B.pth",   # shape/name metadata + non-quantized tensors
    "/tmp/world15b.rwkvq",                # the quantized file itself…
    # "/tmp/world15b.rwkvq_mlx",          # …or a sidecar path (no extension)
    rank=16, alpha=32.0,
    layers=range(12, 24),
)
print(f"trainable: {info['trainable_pct']:.3f}%")

finetune(model, batches, LoRAConfig(lr=1e-4, grad_accum=8, max_steps=2000))
```

`load_lora_rwkvq_model` replaces the big frozen matrices (`r/k/v/o_proj`,
`cmix.key/value`, `head`) with quantized modules *before* their bf16
placeholder weights are materialized from the `.pth`, so the loading peak is
lower too, not just the steady-state footprint — see
`model/convert.py::load_pretrained_partial`. `add_lora_rwkvq` is the
equivalent entry point if you already have a fully-loaded bf16 model in hand
(simpler, but pays the full bf16 loading peak first).

### Backend choice (`native=`)

| `native=` | Mechanism | Measured step time (1.5B, rank 16, top-half layers) | Notes |
|---|---|---|---|
| `True` (default) | Repacked into MLX's own `quantized_matmul` | 0.7-0.8s — ties stock QLoRA exactly (same underlying kernel) | MLX's packing rule verified for 4/5/6/8 bits |
| `False` | Custom fused Metal dequant kernel | 1.2-1.3s | Best memory footprint of the three; bit-width generic; doesn't depend on MLX-internal packing details |
| `"hybrid"` | Native code layout + compact scale/bias unpacked on the fly | 0.8-0.9s | Didn't clearly beat the other two in measurement; kept for reference |

If you want the smallest possible memory footprint, use `native=False`. If you
want QLoRA training speed to exactly match the stock path while still getting
`rwkv-quant`'s calibrated accuracy, use `native=True`.

`native=` only concerns `sb6` tensors, i.e. the `compression` preset. The step
times above were measured in July, when `reduction` was still written in `sb6`;
`reduction` now stores `sym`, which MLX has no native kernel for (blocks of 16),
so its tensors always take the `sym` kernel whatever `native=` says.

### Caveats

- **`emb.weight` is held dense in memory.** The file stores it quantized, but
  embedding lookup is a gather, not `x @ W^T`, so the loader dequantizes the
  table once (bf16) regardless of preset.
- **`merge_lora()` makes the merged projections dense.** A delta cannot be
  folded into quantized codes without re-quantizing, so each wrapped
  projection becomes a plain `nn.Linear` holding the dequantized weight plus
  the adapter (bf16 by default, `merge_lora(model, dtype=...)` otherwise); the
  layers without adapters stay quantized. That raises memory by the dense size
  of the wrapped projections. To keep the base small, keep base + adapter
  composed at inference time. There's no built-in "bake the adapter into a new
  quantized file" step yet.
- **The old "`native=` only works at `bits=6`" restriction is gone.** It existed
  because MLX's internal bit packing had only been reverse-engineered at six
  bits. It has since been checked at 4, 5, 6 and 8 and the rule is the same one
  everywhere, so COMPRESSION (mixed 4/5-bit groups) works too — see
  `rwkv-quant/tests/probe_mlx_native_packing.py`. Worth knowing how that check
  is done, because the obvious way gets it backwards: compare the integer
  **codes**, not the reconstructed `q*scale + bias`. The latter differs by
  fp16 rounding inside the kernel and shows 75-81% agreement at *every* bit
  width, including the one already known to work.

---

## `LoRAConfig` and `finetune`

```python
from rwkv_metal.lora import LoRAConfig, finetune

cfg = LoRAConfig(
    # Optimization
    lr           = 1e-4,     # keep small for pretrained bases (2e-3 diverges)
    grad_clip    = 1.0,
    weight_decay = 0.0,
    beta1        = 0.9,
    beta2        = 0.95,
    adam_eps     = 1e-8,

    # Schedule
    max_steps    = 2000,
    grad_accum   = 8,        # effective batch via accumulation; keep micro-batch low
    warmup_steps = 0,

    # Memory recipe
    grad_checkpoint = True,  # per-block nn.utils.checkpoint (big RAM + speed win)
    cache_limit_gb  = 1.5,   # mx.set_cache_limit; <=0 disables
    t_chunk         = 0,     # >0: each block runs T in chunks, state passed between them

    # Logging / checkpoints
    log_every    = 10,
    save_every   = 0,        # 0 = save only at the end
    adapter_path = "lora_adapters.safetensors",
)

result = finetune(model, batches, cfg, on_step=None)
# result -> {"final_loss": ..., "steps": ..., "adapter_path": ...}
```

`batches` is any iterable yielding `(x, y)` token-id arrays of shape `[B, T]`,
`(x, y, weights)` with a per-token loss weight `[B, T]`, or packed batches from
`pack_documents` (below). It is automatically cycled, so a small dataset is
fine. The effective batch is `B × grad_accum`.

`on_step(step, loss, peak_gb)` is an optional callback for custom logging.

`finetune()` saves only the adapters (small `.safetensors`), not the base.

---

## Packed batches, loss weights, segments

Documents of different lengths can share a row instead of being right-padded
to the longest one. Each document starts on a 16-token boundary (the kernel's
chunk); at its first token the WKV state and both token shifts restart (from
zeros, or from an attached `state0`), so a packed row gives exactly what
separate runs of its documents give (`tests/test_wkv_docs.py`: bitwise).

```python
from rwkv_metal.pretrain.packing import pack_documents
from rwkv_metal.lora.segments import load_segments_jsonl

tok = rk.WorldTokenizer()
docs, weights = load_segments_jsonl("sft.jsonl", tok.encode, max_tokens=1025)
batches = [pack_documents(docs[i:i + 64], T=1024, weights=weights[i:i + 64])
           for i in range(0, len(docs), 64)]
finetune(model, batches, cfg)
```

`sft.jsonl` lines look like
`{"segments": [{"text": "Q: ...", "train": false}, {"text": "A: ...", "weight": 1.0}], "end_target": 0}`:
the weight of target *t* is the weight of the segment that holds token *t + 1*
(0 when `train` is false), and `end_target` appends that token as a final
target. A negative weight is a soft unlikelihood term, `|w| · p(target)`; the
loss is `Σ term / Σ |w|`. `model.loss(x, y, weights=, mask=, doc_start=)` and
`sequential.value_and_grad(...)` take the same arguments.

Measured (LoRA r16 on World 0.1B, block-by-block backward, 64 documents with
log-normal lengths, T 1024, 4 rows or 4 documents per step): median length 250
— row fill 0.50 → 0.96, real tokens per second **×1.97**; median 600 —
0.65 → 0.96, **×1.47**; peak memory the same (~3.1 GB).

Not supported yet: packing with `t_chunk`, packing in the embedding and
reranker trainers.

## Long sequences: `t_chunk`

The block-by-block backward keeps one block's activations alive — for the
whole length T. With `t_chunk=N` each block runs T in chunks of N: the forward
pass records the block input and the state entering each chunk (WKV + both
shifts), the backward pass walks chunks right to left and hands the state
cotangent to the previous chunk. The gradient is the same (fp32 test: loss
bitwise, gradients within the batching noise floor; on a 1.5B base with bf16
adapters, one extra bf16 rounding per chunk).

QLoRA on the 1.5B `compression` base, LoRA on the top half, B 1:

| T | whole | `t_chunk=1024` | `t_chunk=512` |
|---|---|---|---|
| 4096 | 5.84 GB, 17.6 s | 5.19 GB, 18.4 s | **4.85 GB**, 18.6 s |
| 8192 | 7.86 GB, 36.3 s | 6.52 GB, 36.8 s | **6.10 GB**, 38.4 s |

Memory still grows with T: block inputs for the whole length stay alive.
`StateTuneConfig.t_chunk` does the same for state-tuning.

---

## Saving, loading, merging adapters

```python
from rwkv_metal.lora import save_lora, load_lora, merge_lora, lora_state

# Save / load just the adapter tensors
save_lora(model, "adapters.safetensors")
model = load_lora(model, "adapters.safetensors")

# Inspect adapter tensors
state = lora_state(model)            # dict[str, mx.array]

# Merge adapters back into plain nn.Linear (for inference / export)
model = merge_lora(model)            # LoRALinear -> nn.Linear with W += scale·B·A
```

Adapter save/load is exact (bit-identical). `merge_lora` folds the adapter into
the base weight and replaces `LoRALinear` with a plain `nn.Linear`, so the merged
model has zero LoRA overhead at inference. Over a quantized base (stock QLoRA or
`.rwkvq`) the merged layer is dense, see the caveat above; before 2026-10-08 it
added the delta to the packed codes of `nn.QuantizedLinear` and failed on
`.rwkvq` bases. Gate: `tests/test_rwkvq_downstream.py`.

---

## The validated recipe (why these defaults)

`finetune()` encodes a recipe validated empirically on a real World 1.5B base
(see the project notes). The key rules:

1. **`nn.value_and_grad(model, loss_fn)`**, not `mx.value_and_grad`. The latter
   differentiates the whole tree and ignores `freeze()`, so it would train the
   base too. `nn.value_and_grad` respects `trainable_parameters()`.

2. **No `mx.compile`.** For LoRA on big models, compile was measured ~5.5× *slower*
   (43 vs 239 tok/s) with no memory benefit — the custom-function WKV across many
   layers doesn't cache well in the compiled graph.

3. **`nn.utils.checkpoint` per block** (via `grad_checkpoint=True`). On 1.5B this
   gave both **−2.9× peak memory and +2.2× speed** (the earlier slowness was memory
   pressure / swap; checkpointing removed it). Use the framework's flag, not a bare
   `mx.checkpoint` (which drops adapter-parameter gradients and stalls the loss).

4. **`mx.set_cache_limit`** (via `cache_limit_gb`). The Metal buffer cache defaults
   to ~2.25 GB resident; capping it stops "swap while RAM is free".

5. **`lr=1e-4, alpha=16, grad_clip=1.0` for pretrained bases.** Aggressive updates
   (`lr=2e-3, alpha=32`) diverge instantly on a strong model (3.02 → 13.9). Small
   `lr` converges smoothly.

6. **Effective batch via grad accumulation.** Throughput is roughly flat across
   batch size (the GPU is saturated by the `B·T` dimension), so a low micro-batch
   with `grad_accum` keeps memory down while raising the effective batch — batch is
   a quality lever, not a speed lever.

---

## Memory levers

In order of impact for large-model LoRA on 16 GB:

| Lever | How | Effect |
|---|---|---|
| QLoRA 4-bit base | `quantize_base_model(m, 4)` + `add_lora(quantize_base=4)` | base ~4× smaller (active ~0.9 GB on 1.5B) |
| Gradient checkpoint | `LoRAConfig(grad_checkpoint=True)` | ~2.5–2.9× less peak, often faster; needs MLX ≥ 0.32.5 for its full effect |
| Fewer trainable layers | `add_lora(layers=range(12, 24))` | smaller backward, big speedup |
| Cache limit | `LoRAConfig(cache_limit_gb=1.5)` | stops swap under free RAM |
| Effective batch | `LoRAConfig(grad_accum=N)` | large batch without large activations |
| Head in pieces | `LoRAConfig(loss_chunk_tokens=256)` | logits held for 256 positions of the **whole batch** at a time (`[256, 65536]` fp32), not per row |
| Block inputs with a stride | `lora.sequential.value_and_grad(..., trace_stride=2)` | under the block-by-block backward keeps every 2nd block input and recomputes the rest; bit-identical gradient, up to one more forward |

The remaining "floor" (forward + the cross-entropy over a 65536 vocab) does not
depend on the backward pass. Since MLX 0.32 `nn.losses.cross_entropy` runs a
fused Metal kernel (`mx.fast.cross_entropy`) on the GPU, so the softmax no
longer adds its own `[N, V]` copies; the logits themselves are still
materialized — see the note in the repo README.

**Gradient checkpoint vs block-by-block backward on MLX 0.32.5.** MLX 0.32.5
fixed the scheduling of `mx.checkpoint` recomputation (ml-explore/mlx #4907),
which was the reason the block-by-block backward exists. Measured again on the
World 0.1B, LoRA rank 16 on all layers, batch 1, `cache_limit_gb=1.5`, peak
footprint from `/usr/bin/time -l` (`experiments/bench_lora_ckpt_vs_seq.py`):

| T | `grad_checkpoint`, 0.31.2 | `grad_checkpoint`, 0.32.5 | block-by-block, 0.31.2 | block-by-block, 0.32.5 |
|---|---|---|---|---|
| 1024 | 2.69 GB, 797 ms | 2.30 GB, 740 ms | 1.91 GB, 777 ms | **1.78 GB**, 735 ms |
| 2048 | 3.88 GB, 1576 ms | 3.24 GB, 1478 ms | 2.37 GB, 1551 ms | **2.23 GB**, 1470 ms |

Checkpointing got cheaper (+0.94 GB per 1024 tokens instead of +1.19 GB), but
the block-by-block backward still grows by only +0.45 GB per 1024 tokens at the
same speed, so it stays the default. Losses are identical across all four.

---

## Full example: LoRA on World 1.5B

```python
import mlx.core as mx
import rwkv_metal as rk
from rwkv_metal.lora import LoRAConfig, finetune, quantize_base_model

mx.set_cache_limit(int(1.5e9))

# 1. Load official weights + World tokenizer
model, cfg = rk.load_pretrained("weights/RWKV-x070-World-1.5B.pth")
tok = rk.WorldTokenizer()

# 2. QLoRA: 4-bit big frozen matrices, LoRA on the top 12 layers
quantize_base_model(model, bits=4)
model, info = rk.add_lora(model, rank=16, alpha=16.0,
                          quantize_base=4, layers=range(12, 24))
print(f"trainable: {info['trainable_pct']:.3f}%")

# 3. Build batches from your data (World-tokenized)
def batches(ctx=256, B=1):
    ids = tok.encode(open("data.txt", encoding="utf-8").read())
    n = (len(ids) - 1) // ctx
    i = 0
    while True:
        s = (i % n) * ctx
        x = mx.array(ids[s:s+ctx]).reshape(1, ctx)
        y = mx.array(ids[s+1:s+ctx+1]).reshape(1, ctx)
        i += 1
        yield x, y

# 4. Fine-tune (small lr for a strong base!)
finetune(model, batches(), LoRAConfig(
    lr=1e-4, grad_clip=1.0, max_steps=2000, grad_accum=8,
    grad_checkpoint=True, cache_limit_gb=1.5,
    adapter_path="world15b_lora.safetensors",
))
```

See also: [`pretraining.md`](./pretraining.md) for training from scratch.
