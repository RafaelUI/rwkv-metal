# rwkv-metal

**RWKV-7 on Apple Silicon — pretraining, LoRA/QLoRA, and a custom Metal WKV-7 kernel.**

`rwkv-metal` is [ImpulseLeap](https://www.impulseleap.com)'s framework for training
and fine-tuning [RWKV-7 "Goose"](https://github.com/BlinkDL/RWKV-LM) models on
Apple Silicon (M-series) using [MLX](https://github.com/ml-explore/mlx). The
WKV-7 recurrence — the part that doesn't map onto standard ops — runs as a
hand-written Metal kernel with a checkpointed backward pass, so training is
fast and fits in unified memory.

- Train RWKV-7 **from scratch** with a simple config.
- **LoRA / QLoRA** fine-tune your own checkpoints or official RWKV-7 World weights,
  also over a quantized `.rwkvq` base.
- **Top-layer training** over a quantized `.rwkvq` base: the top N layers are
  unpacked to dense fp32 weights, the bottom stays compressed.
- **State-tuning**: the base frozen, only the initial state of the recurrence
  trained (0.1B: 0.59 M numbers), kept in its own file with a fingerprint of the
  base; a trained state and a folded prompt are one pluggable object.
- **Text embeddings**: pooled sentence vectors, contrastive fine-tuning, GradCache.
- **Reranking**: a cross-encoder that scores query–document pairs off the
  recurrent state, with a cacheable document prefix.
- **Recurrent state as a first-class object**: streaming decode, prefix caching,
  exact right-padding for ragged batches.
- A custom **Metal WKV-7 kernel** (forward + checkpointed backward + inference).
- Designed for **16 GB** Macs: bf16, gradient checkpointing, QLoRA 4-bit base.

---

## Install

Requires macOS on Apple Silicon, Python 3.10+ and MLX 0.32.5+ (gradient
checkpointing relies on a scheduling fix in that release; see
[docs/pretraining.md](docs/pretraining.md#memory-what-actually-uses-ram)).

```bash
pip install rwkv-metal
pip install -e .
# optional extras:
pip install -e ".[data]"    # tokenizers, for .txt -> .bin tokenization
pip install -e ".[wandb]"   # Weights & Biases logging
pip install -e ".[rwkvq]"   # rwkv-quant, for .rwkvq bases (pulls PyTorch)
```

You can also run without installing, from the repo root:

```bash
python pretrain.py --preset 25m --train_data data/train.bin --val_data data/val.bin
```

---

## Quick start

### Pretraining from scratch

```python
import rwkv_metal as rk

rk.pretrain(rk.preset("25m",
    train_data = "data/train.bin",      # uint16 token ids, or a .txt + tokenizer
    val_data   = "data/val.bin",
    vocab_size = 21248,
    max_tokens = 3_000_000_000,
))
```

See **[docs/pretraining.md](docs/pretraining.md)** for the full config, presets,
data formats, precision, and memory guidance.

### LoRA / QLoRA fine-tuning

```python
import rwkv_metal as rk
from rwkv_metal.lora import LoRAConfig, finetune, quantize_base_model

# Load official RWKV-7 World weights (torch-free .pth loader) + World tokenizer
model, cfg = rk.load_pretrained("weights/RWKV-x070-World-1.5B.pth")
tok = rk.WorldTokenizer()

# QLoRA: 4-bit frozen base, LoRA on the top 12 layers
quantize_base_model(model, bits=4)
model, info = rk.add_lora(model, rank=16, alpha=16.0,
                          quantize_base=4, layers=range(12, 24))
print(f"trainable: {info['trainable_pct']:.3f}%")

finetune(model, batches, LoRAConfig(lr=1e-4, grad_accum=8, max_steps=2000))
```

See **[docs/lora.md](docs/lora.md)** for the full LoRA/QLoRA guide and the
validated low-memory recipe.

### Inference

```python
import mlx.core as mx
import rwkv_metal as rk

model, cfg = rk.load_pretrained("weights/RWKV-x070-World-1.5B.pth")
tok = rk.WorldTokenizer()

ids = tok.encode("User: What is the capital of France?\n\nAssistant:")
logits = model(mx.array(ids)[None, :])[0, -1]   # next-token distribution
```

Works the same way for a quantized `.rwkvq` checkpoint (2-3x smaller, via the
companion [rwkv-quant](https://github.com/RafaelUI/rwkv-quant) repo). See
**[docs/inference.md](docs/inference.md)** for sampling, streaming decode with
state, and the quantized-inference pipeline.

### Embeddings

RWKV folds a whole sequence into a fixed-size state, so a pooled hidden state is
already a usable sentence embedding — no head, no training:

```python
from rwkv_metal.embedding import Embedder, cosine_similarity_matrix

emb = Embedder(model, tok)
vecs = emb(["The cat sits by the window.",
            "A cat settled on the windowsill.",
            "The share price fell three percent."])   # [3, D], L2-normalized
print(cosine_similarity_matrix(vecs))
```

Contrastive fine-tuning turns that rough signal into a real retrieval model
(held-out MRR 0.035 → 0.725 in 750 steps, measured). See
**[docs/embedding.md](docs/embedding.md)**.

### Reranking

Second stage: a cross-encoder that reads the query and the document *together*
and scores the pair, reading straight off the recurrent state.

```python
from rwkv_metal.reranker import Reranker, RerankerInference

# config (which base layers the head reads) is stored in the checkpoint
model = Reranker.from_head(base, "reranker_head.safetensors")
rr = RerankerInference.from_checkpoint(model, tok, "reranker_head.safetensors")

for doc_id, score in rr.rank("how do bees overwinter?", docs, top_k=5):
    print(f"{score:+.2f}  {docs[doc_id][:80]}")
```

The template puts the document before the query, so `Document: …` is a cacheable
prefix — `rr.build_index(docs)` precomputes it and each later query costs only
its own tokens (73 ms → 3.5 ms per pair on a 0.1B base). Training the head runs
on cached states, which makes an epoch over tens of thousands of pairs take
seconds. See **[docs/reranker.md](docs/reranker.md)**.

### State-tuning

The base stays frozen and only the initial state is trained — by default the
WKV matrix of every layer. On Russian prose it lowers held-out loss by 0.066 on
0.1B and by ~0.05 on 0.4B, the same over a dense base and over its `.rwkvq`
files, and a state moves between a model and its quantized files keeping
94–100% of the gain.

```python
from rwkv_metal import attach_state, load_state
from rwkv_metal.lora import StateTuneConfig, state_tune

state_tune(model, batches, StateTuneConfig(max_steps=500, state_path="task.state.safetensors"))

state, meta = load_state("task.state.safetensors", model)   # refuses a different base
attach_state(model, state)                                  # every pass starts from it
```

See **[docs/state-tuning.md](docs/state-tuning.md)** — attaching and prompt
caches, the file and the fingerprint, the learning rate (the often-quoted
1 -> 0.01 destroys the model; 3e-4 is measured), embeddings, cost, and the
official RWKV-PEFT state format (`blocks.N.att.time_state`, read and written
without torch).

### Packed batches and long sequences

```python
from rwkv_metal.pretrain.packing import pack_documents

batch = pack_documents(docs, T=1024)          # documents share rows, no right padding
finetune(model, [batch], LoRAConfig(max_steps=100))
finetune(model, long_batches, LoRAConfig(t_chunk=512))   # T 8192 on 1.5B: 7.9 -> 6.1 GB
```

Packing restarts the state at each document (exactly equal to separate runs)
and gave ×1.5–2 real tokens per second on ragged data; per-token loss weights,
segment JSONL and a soft unlikelihood term come with it. See
[docs/lora.md](docs/lora.md).

---

## What's inside

```
rwkv_metal/
├── kernel/       Metal WKV-7 kernel: forward, checkpointed backward, inference,
│                 stateful variants + a pure-Python reference for correctness
├── model/        RWKV7 (from-scratch) and RWKV7X070 (official x070 weights),
│                 RWKVState, pluggable initial states and state files,
│                 official time_state .pth import/export,
│                 torch-free .pth loader / converter
├── pretrain/     PretrainConfig, presets, dataset loaders, training loop, CLI,
│                 document packing
├── lora/         LoRA/QLoRA engine, high-level finetune(), QLoRA helpers,
│                 .rwkvq bases, top-layer training, state-tuning,
│                 backward block by block (optionally in chunks of T),
│                 segment JSONL
├── embedding/    pooling head, contrastive losses, curriculum trainer, GradCache
├── reranker/     cross-encoder head over the state, state cache, inference API
└── tokenizer/    RWKV World tokenizer (65536-token vocab)
```

Two architectures share the same LoRA target names, so the LoRA engine works
with either:

| | `RWKV7X070` | `RWKV7` |
|---|---|---|
| Purpose | official x070: pretraining (default) and official weights | simplified model, checkpoints trained up to 0.4.0 |
| decay bias `w0` | yes (official curve) | no |
| `ln_x` | GroupNorm (per head) | LayerNorm |
| low-rank size | derived from model width | fixed 64 |
| token-shift | zero-padded per block | zero-padded per block |
| state API (`return_state`, `mask`) | yes | yes |
| pair with | `init_x070()` / `load_pretrained()` | `init_weights()` (`PretrainConfig(arch="simple")`) |

> **Fixed: `RWKV7` used to leak future information.** It carried token-shift
> *between* blocks — block `i+1` received block `i`'s **last** output as its
> "previous token", which is in the future relative to position 0. The damage
> was smaller than it sounds: the perturbation walks forward one position per
> layer, so it touched the first ~`n_layer` positions of the window (measured
> `max|Δh|` 0.209 at position 0, under 0.007 after that, nothing past position
> 9 for a 6-layer model at ctx 512), and a 400-step from-scratch A/B came out
> within noise. It mattered because train and serve disagreed and because
> "continue from a saved state" could not be defined. Both architectures now
> zero-pad per block, both are causal (`tests/test_wkv7_state.py`), and both
> support the state API. `RWKV7(cfg, legacy_token_shift=True)` reproduces the
> old behaviour for checkpoints trained before the fix.

---

## The Metal WKV-7 kernel

The WKV-7 recurrence is bandwidth-bound (~1 FLOP/byte) and sequential, so it
doesn't fit standard fused ops. The kernel handles the whole sequence in one
forward dispatch and one backward dispatch, checkpointing the hidden state every
16 tokens so the backward pass reconstructs each chunk stably (avoids the
`(1/decay)^T` blow-up of full reconstruction).

Roughly 7–8× faster than a pure-Python einsum baseline on the same model, and
verified against the Python reference (`wkv7_train_py`) to ~4e-8 — the level of
float32 reassociation noise, against a 1e-5 test tolerance.

Since 0.5.1 the training kernels are **v3**: each column of the state is split across
4 SIMD lanes (`simd_shuffle_xor` reductions) instead of one thread holding three 64-float
arrays. The old backward kernel spilled 800 bytes of registers per thread (Xcode GPU
profile: 96 registers, ALU 4.7 %); v3 spills 192 and runs WKV fwd+bwd ~2.2× faster
(23.3 → 10.2 ms at B16 T512 H4). A pretraining step takes 0.82–0.92 of its former time,
and every fine-tuning path (LoRA, QLoRA, top layers, state-tuning, long sequences, packing)
uses the same kernel. Only the summation order changes (~2.5e-7). `WKV_V3=0` restores v2.

Three entry points, all sharing the same kernels:

| | |
|---|---|
| `wkv7_train(r,w,k,v,a,b)` | training, zero initial state |
| `wkv7_train_with_state(..., h_in)` | training/inference with an explicit state, differentiable **through** `h_in` |
| `wkv7_step(..., h_in)` | one token, plain MLX ops — the kernel needs `T` divisible by 16, so a single token would otherwise cost sixteen |

`w_raw=True` passes the decay before its activation; the kernel computes
`w = exp(-e^-0.5 · sigmoid(raw))` and its gradient in fp32 (the model does
this by default since 0.5.0). `doc_reset=[B, T/16]` restarts the state from
`h_in` at the marked chunks — documents packed into one row.

---

## Open problems / contributions welcome

A few things are deliberately **not** implemented yet — good entry points for
the community:

- **Head + cross-entropy in one Metal kernel.** The loss over a large vocabulary
  (World = 65536) materializes a `[B·T, vocab]` logits tensor, which sets a memory
  "floor" for big models / long contexts. Since MLX 0.32 the softmax part is a
  fused kernel (`mx.fast.cross_entropy`, used by `nn.losses.cross_entropy`), but
  the logits are still materialized. Chunking in Python with a checkpoint per
  piece (`PretrainConfig.loss_chunk_tokens`) now works on MLX 0.32.5, but only
  pays off together with a cache limit (see docs/pretraining.md). The full fix
  is a **single Metal kernel** that
  streams over the vocab on-GPU (online softmax for the forward, softmax-form
  gradients for the backward), in the same spirit as the WKV kernel. This would
  lower the floor for 2.9B+ models. **If you want to benchmark or implement
  this, PRs are welcome.**
- **A `model.generate()`.** State plumbing for streaming decode is in place
  (`body(idx, state=..., return_state=True)`); the sampler, stop conditions and
  batching wrapper are not. A single-token step costs ~10.6 ms at `B=1` on
  0.1B, and `mx.compile` only takes it to 9.9 ms — unlike the reranker head,
  this path is not dispatch-bound, so the win has to come from elsewhere.
- **Reranker on a non-frozen base.** Training the head on cached states is what
  makes it cheap, but it rules out LoRA on the base. An online-encoding trainer
  would trade speed for that flexibility.
- **Larger models (2.9B+)** end-to-end on 16 GB.
- **Instruction-tuning datasets / pipelines** for the World models.

---

## Acknowledgements

- RWKV-7 "Goose" architecture and official weights by [BlinkDL](https://github.com/BlinkDL/RWKV-LM).
- Built on [MLX](https://github.com/ml-explore/mlx) by Apple.

## License

Apache-2.0.

## Author

Alexei Goncharov
