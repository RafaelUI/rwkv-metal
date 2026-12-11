"""Замер: упаковка документов (pretrain/packing.py) против правого паддинга.

LoRA r16 на всех слоях World 0.1B (bf16), обратный проход по блокам (как finetune).
Документы разной длины (логнормально, медиана --median, обрезка [32, T]); токены
случайные -- на скорость не влияют. Плечи:
  pad  -- микробатчи по --B документов в случайном порядке, правый паддинг до самого
          длинного в микробатче (кратно 16), маска и вес 0 на паддинге;
  pack -- строки длины T, по --B строк на шаг (тот же предел позиций на шаг B*T).
Эпоха прогрева, затем замеряемая эпоха по тем же документам. Память -- снаружи:
/usr/bin/time -l (peak memory footprint).

    /usr/bin/time -l python experiments/bench_packing.py --arm pack
"""
import argparse, os, time
import numpy as np
import mlx.core as mx
import mlx.optimizers as optim
import rwkv_metal as rk
from rwkv_metal.lora import sequential as seq
from rwkv_metal.pretrain.packing import pack_documents, pad_documents

p = argparse.ArgumentParser()
p.add_argument("--arm", choices=["pad", "pack"], required=True)
p.add_argument("--path", default="~/Develop/SwiftRWKV/.testdata/RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth")
p.add_argument("--n_docs", type=int, default=64)
p.add_argument("--median", type=int, default=250)
p.add_argument("--sigma", type=float, default=0.8)
p.add_argument("--T", type=int, default=1024)
p.add_argument("--B", type=int, default=4)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

rng = np.random.default_rng(a.seed)
lens = np.clip(np.exp(rng.normal(np.log(a.median), a.sigma, a.n_docs)).astype(int), 32, a.T) + 1
docs = [rng.integers(0, 65536, n).tolist() for n in lens]

if a.arm == "pad":
    order = rng.permutation(a.n_docs)
    batches = [pad_documents([docs[i] for i in order[j:j + a.B]]) for j in range(0, a.n_docs, a.B)]
else:
    pb = pack_documents(docs, a.T)
    R = pb.x.shape[0]
    batches = []
    for j in range(0, R, a.B):
        sl = slice(j, min(j + a.B, R))
        batches.append(type(pb)(pb.x[sl], pb.y[sl], pb.mask[sl], pb.weights[sl], pb.doc_start[sl],
                                [], int(pb.mask[sl].sum().item()), pb.x[sl].size))
real = sum(b.real_tokens for b in batches)
slots = sum(b.slots for b in batches)

m, _ = rk.load_pretrained(os.path.expanduser(a.path))
m.set_dtype(mx.bfloat16)
mx.random.seed(0)
m, _ = rk.add_lora(m, rank=16, alpha=32.0)
mx.set_cache_limit(int(1.5e9))
opt = optim.AdamW(learning_rate=1e-5)


def epoch():
    losses = []
    for b in batches:
        ds = b.doc_start if a.arm == "pack" else None
        loss, g = seq.value_and_grad(m, b.x, b.y, 256, weights=b.weights, mask=b.mask, doc_start=ds)
        opt.update(m, g)
        mx.eval(loss, m.trainable_parameters(), opt.state)
        losses.append(loss.item())
    return losses


epoch()
t0 = time.perf_counter()
ls = epoch()
dt = time.perf_counter() - t0
print(f"RESULT arm={a.arm} docs={a.n_docs} median={a.median} T={a.T} B={a.B} steps={len(batches)} "
      f"real={real} slots={slots} fill={real/slots:.3f} epoch_s={dt:.2f} real_tok_s={real/dt:.0f} "
      f"loss_mean={np.mean(ls):.4f}")
