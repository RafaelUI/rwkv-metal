"""QLoRA поверх .rwkvq (один файл, load_rwkvq_model): шаг обучения на одном батче.

Обновляет адаптеры AdamW на фиксированном батче случайных токенов: лосс обязан падать,
градиенты -- конечны. Память -- снаружи (/usr/bin/time -l), кэш MLX 1.5e9 как в finetune.
"""
import argparse, math, os, time
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten
import rwkv_metal as rk
from rwkv_metal.lora import sequential as seq

p = argparse.ArgumentParser()
p.add_argument("--path", default="~/Develop/tests/rwkv7-g1l-1.5b-ctx34304.rwkvq")
p.add_argument("--mode", choices=["ckpt", "seq"], default="seq")
p.add_argument("--layers", default="top", choices=["top", "all"])
p.add_argument("--T", type=int, default=512)
p.add_argument("--B", type=int, default=1)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--text", action="store_true", help="батч из docs/*.md (World-токенизатор) вместо случайных токенов")
p.add_argument("--steps", type=int, default=8)
p.add_argument("--t_chunk", type=int, default=0, help="seq: блоки кусками по T (value_and_grad_tchunk)")
a = p.parse_args(); a.path = os.path.expanduser(a.path)
mx.set_cache_limit(int(1.5e9))
t0 = time.perf_counter()
from rwkv_quant.formats import codec
man, _ = codec.open_rwkvq(os.path.expanduser(a.path)); L = man["n_layer"]
layers = range(L // 2, L) if a.layers == "top" else None
model, cfg, info = rk.lora.load_rwkvq_model(a.path, rank=16, alpha=32.0, layers=layers, verbose=False)
load_s = time.perf_counter() - t0
mx.random.seed(0)
if a.text:
    import glob
    ids = rk.WorldTokenizer().encode("\n\n".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob("docs/*.md"))))
    need = a.B * (a.T + 1); assert len(ids) >= need, len(ids)
    arr = mx.array(ids[:need]).reshape(a.B, a.T + 1)
    x, y = arr[:, :-1], arr[:, 1:]
else:
    x = mx.random.randint(0, 65536, (a.B, a.T)); y = mx.random.randint(0, 65536, (a.B, a.T))
opt = optim.AdamW(learning_rate=a.lr)
if a.mode == "ckpt":
    model._grad_ckpt = True
    gf = nn.value_and_grad(model, lambda x, y: model.loss(x, y).astype(mx.float32))
    vg = lambda: gf(x, y)
else:
    model._grad_ckpt = False
    vg = ((lambda: seq.value_and_grad_tchunk(model, x, y, a.t_chunk, loss_chunk=256)) if a.t_chunk
          else (lambda: seq.value_and_grad(model, x, y, loss_chunk=256)))
losses, times = [], []
for i in range(a.steps):
    t1 = time.perf_counter()
    l, g = vg()
    opt.update(model, g)
    mx.eval(l, model.trainable_parameters(), opt.state)
    times.append(time.perf_counter() - t1); losses.append(l.item())
    if i == 0:
        finite = all(bool(mx.isfinite(v).all()) for _, v in tree_flatten(g))
st = sorted(times[2:]) if len(times) > 3 else times
print(f"RESULT mlx={mx.__version__} L={L} D={man['n_embd']} mode={a.mode} t_chunk={a.t_chunk} lora={a.layers} T={a.T} B={a.B} "
      f"trainable={info['trainable_pct']:.3f}% load_s={load_s:.1f} step_ms={1000*st[len(st)//2]:.0f} "
      f"text={a.text} lr={a.lr} grads_finite={finite} loss {losses[0]:.4f}->{losses[-1]:.4f}")
