"""WKV fwd / fwd+bwd отдельно: время на последовательность при разном B (H=4, T=512)."""
import sys, time, statistics
import mlx.core as mx
from rwkv_metal.kernel.wkv7 import wkv7
import importlib
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")
H, S, T = int(sys.argv[1]) if len(sys.argv) > 1 else 4, 64, 512
def med(fn, n=10, warm=3):
    for _ in range(warm): mx.eval(fn())
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); mx.eval(fn()); ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)
for B in (2, 4, 8, 16, 32, 64):
    ks = mx.random.split(mx.random.key(1), 7)
    rnd = lambda i, s=1.0: (mx.random.normal((B, T, H, S), key=ks[i]) * s).astype(mx.bfloat16)
    r, w, k, v = rnd(0), rnd(1), rnd(2, 0.3), rnd(3)
    kk = rnd(4); kk = (kk / mx.sqrt((kk.astype(mx.float32) ** 2).sum(-1, keepdims=True))).astype(mx.bfloat16)
    aa = mx.sigmoid(rnd(5)).astype(mx.bfloat16); cot = rnd(6).astype(mx.float32)
    mx.eval(r, w, k, v, kk, aa, cot)
    def f(r, w, k, v, kk, aa):
        out, _ = wkv7(r, w, k, v, -kk, kk * aa, training=True, w_raw=True)
        return (out.astype(mx.float32) * cot).sum()
    tf = med(lambda: mx.compile(f)(r, w, k, v, kk, aa))
    g = mx.compile(mx.grad(f, argnums=(0, 1, 2, 3, 4, 5)))
    tb = med(lambda: g(r, w, k, v, kk, aa))
    print(f"H={H} B={B:3d} TG={B*H:4d}  fwd {tf:7.2f} ms ({tf/B:.3f}/seq)   fwd+bwd {tb:7.2f} ms ({tb/B:.3f}/seq)", flush=True)
