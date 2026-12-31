"""Пробник: градиенты v3 с правкой (KPATCH) против v3 без правки и скорость fwd+bwd, в одном процессе
нельзя (правка глобальная), поэтому: сохраняем градиенты в npz и сравниваем между запусками.
python kp_run.py kp_check.py OUT.npz [B T H]"""
import sys, time, statistics, importlib
import numpy as np
import mlx.core as mx
from rwkv_metal.kernel.wkv7 import wkv7
out = sys.argv[1]
B, T, H = (int(x) for x in (sys.argv[2:5] if len(sys.argv) > 4 else (16, 512, 4)))
ks = mx.random.split(mx.random.key(1), 7)
rnd = lambda i, s=1.0: (mx.random.normal((B, T, H, 64), key=ks[i]) * s).astype(mx.bfloat16)
r, w, k, v = rnd(0), rnd(1), rnd(2, 0.3), rnd(3)
kk = rnd(4); kk = (kk / mx.sqrt((kk.astype(mx.float32) ** 2).sum(-1, keepdims=True))).astype(mx.bfloat16)
aa = mx.sigmoid(rnd(5)).astype(mx.bfloat16); cot = rnd(6).astype(mx.float32)
mx.eval(r, w, k, v, kk, aa, cot)
def f(r, w, k, v, kk, aa):
    o, _ = wkv7(r, w, k, v, -kk, kk * aa, training=True, w_raw=True)
    return (o.astype(mx.float32) * cot).sum()
g = mx.compile(mx.grad(f, argnums=(0, 1, 2, 3, 4, 5)))
gs = g(r, w, k, v, kk, aa); mx.eval(gs)
np.savez(out, *[np.array(x.astype(mx.float32)) for x in gs])
ts = []
for _ in range(3): mx.eval(g(r, w, k, v, kk, aa))
for _ in range(20):
    t0 = time.perf_counter(); mx.eval(g(r, w, k, v, kk, aa)); ts.append((time.perf_counter() - t0) * 1000)
print(f"B{B} T{T} H{H}: fwd+bwd {statistics.median(ts):.2f} мс (мин {min(ts):.2f})", flush=True)
