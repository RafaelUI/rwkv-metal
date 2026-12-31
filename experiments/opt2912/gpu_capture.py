"""Захват одного вызова WKV fwd+bwd в .gputrace (Metal frame capture через MLX) для gpudebug.
Запуск: MTL_CAPTURE_ENABLED=1 .venv/bin/python experiments/opt2912/gpu_capture.py --v3 1 --out /tmp/opt2912/wkv_v3.gputrace"""
import argparse, importlib
import mlx.core as mx
from rwkv_metal.kernel.wkv7 import wkv7
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")
p = argparse.ArgumentParser()
p.add_argument("--v3", type=int, default=1); p.add_argument("--B", type=int, default=16)
p.add_argument("--T", type=int, default=512); p.add_argument("--H", type=int, default=4)
p.add_argument("--out", required=True)
a = p.parse_args()
CK.V3 = bool(a.v3)
ks = mx.random.split(mx.random.key(1), 7)
rnd = lambda i, s=1.0: (mx.random.normal((a.B, a.T, a.H, 64), key=ks[i]) * s).astype(mx.bfloat16)
r, w, k, v = rnd(0), rnd(1), rnd(2, 0.3), rnd(3)
kk = rnd(4); kk = (kk / mx.sqrt((kk.astype(mx.float32) ** 2).sum(-1, keepdims=True))).astype(mx.bfloat16)
aa = mx.sigmoid(rnd(5)).astype(mx.bfloat16); cot = rnd(6).astype(mx.float32)
mx.eval(r, w, k, v, kk, aa, cot)
def f(r, w, k, v, kk, aa):
    out, _ = wkv7(r, w, k, v, -kk, kk * aa, training=True, w_raw=True)
    return (out.astype(mx.float32) * cot).sum()
g = mx.grad(f, argnums=tuple(range(6)))
mx.eval(g(r, w, k, v, kk, aa))            # компиляция ядер до захвата
mx.synchronize()
mx.metal.start_capture(a.out)
mx.eval(g(r, w, k, v, kk, aa))
mx.synchronize()
mx.metal.stop_capture()
print("захвачено", a.out, flush=True)
