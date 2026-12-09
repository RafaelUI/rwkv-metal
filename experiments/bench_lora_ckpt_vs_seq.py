"""LoRA на 0.1B World: grad_checkpoint (nn.value_and_grad) против sequential backward.

Проверка docstring lora/sequential.py после исправления порядка checkpoint в MLX 0.32.5.
Память -- снаружи: /usr/bin/time -l. Кэш MLX ограничен как в finetune (1.5e9).
"""
import argparse, os, time
import mlx.core as mx, mlx.nn as nn
import rwkv_metal as rk
from rwkv_metal.lora import sequential as seq

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["ckpt", "seq"], required=True)
p.add_argument("--T", type=int, default=2048)
p.add_argument("--B", type=int, default=1)
p.add_argument("--steps", type=int, default=6)
a = p.parse_args()
mx.set_cache_limit(int(1.5e9))
path = os.path.expanduser("~/Develop/SwiftRWKV/.testdata/RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth")
model, cfg = rk.load_pretrained(path)
model.set_dtype("bfloat16")
model, info = rk.add_lora(model, rank=16, alpha=16.0)
mx.random.seed(0)
x = mx.random.randint(0, 65536, (a.B, a.T)); y = mx.random.randint(0, 65536, (a.B, a.T))
if a.mode == "ckpt":
    model._grad_ckpt = True
    gf = nn.value_and_grad(model, lambda x, y: model.loss(x, y).astype(mx.float32))
    f = lambda: gf(x, y)
else:
    model._grad_ckpt = False
    f = lambda: seq.value_and_grad(model, x, y, loss_chunk=256)
for i in range(2):
    l, g = f(); mx.eval(l, g)
t0 = time.perf_counter()
for i in range(a.steps):
    l, g = f(); mx.eval(l, g)
dt = (time.perf_counter() - t0) / a.steps
print(f"RESULT mlx={mx.__version__} mode={a.mode} T={a.T} B={a.B} step_ms={1000*dt:.0f} loss={l.item():.5f}")
