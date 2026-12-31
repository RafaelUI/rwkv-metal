"""v3 против v2 и против питоновского эталона (fp32, autograd по einsum): градиенты всех 6 входов + dh_in.
Плюс скорость fwd+bwd при H=4/B=16/T=512 и H=32/B=1/T=512 (форма 1.5B LoRA)."""
import sys, time, statistics
import numpy as np
import mlx.core as mx
sys.path.insert(0, "experiments/opt2912")
import bwd_v3
import importlib
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")
from rwkv_metal.kernel.wkv7 import wkv7_train_with_state, wkv7_train_py_with_state, decay_from_raw

def inputs(B, T, H, seed=0, dt=mx.float32):
    ks = mx.random.split(mx.random.key(seed), 8)
    rnd = lambda i, s=1.0: (mx.random.normal((B, T, H, 64), key=ks[i]) * s)
    r, wr, k, v = rnd(0), rnd(1) * 2, rnd(2, 0.3), rnd(3)
    kk = rnd(4); kk = kk / mx.sqrt((kk ** 2).sum(-1, keepdims=True))
    aa = mx.sigmoid(rnd(5)); cot = rnd(6); h0 = mx.random.normal((B, H, 64, 64), key=ks[7]) * 0.1
    cast = lambda z: z.astype(dt)
    return [cast(z) for z in (r, wr, k, v, kk, aa)], cot, h0

def grads(fn, xs, cot, h0, w_raw=True):
    def f(r, w, k, v, kk, aa, h):
        out, hT = fn(r, w, k, v, -kk, kk * aa, h, w_raw)
        return (out.astype(mx.float32) * cot).sum() + (hT * 0.01).sum()
    g = mx.grad(f, argnums=tuple(range(7)))(*xs, h0)
    mx.eval(g); return g

def ref_fn(r, w, k, v, a, b, h, w_raw):
    return wkv7_train_py_with_state(r, decay_from_raw(w) if w_raw else w, k, v, a, b, h)

def kern_fn(r, w, k, v, a, b, h, w_raw):
    return wkv7_train_with_state(r, w, k, v, a, b, h, w_raw=w_raw)

names = ["dr", "dw", "dk", "dv", "dkk", "daa", "dh0"]
B, T, H = 2, 64, 2
xs, cot, h0 = inputs(B, T, H)
g_ref = grads(ref_fn, xs, cot, h0)
bwd_v3.install(0); g_v2 = grads(kern_fn, xs, cot, h0)
def rel(a, b): return float(mx.abs(a - b).max() / (mx.abs(b).max() + 1e-30))
print("v2 vs ref:", " ".join(f"{n}={rel(a,b):.1e}" for n, a, b in zip(names, g_v2, g_ref)))
for P in (1, 2, 4, 8, 16):
    bwd_v3.FWD_P = 0; bwd_v3.install(P); g3 = grads(kern_fn, xs, cot, h0)
    print(f"v3 P={P:2d} vs ref:", " ".join(f"{n}={rel(a,b):.1e}" for n, a, b in zip(names, g3, g_ref)),
          "| vs v2 max", f"{max(rel(a,b) for a,b in zip(g3, g_v2)):.1e}")

bwd_v3.install(4)
def outs(xs, h0):
    o, hT = kern_fn(xs[0], xs[1], xs[2], xs[3], -xs[4], xs[4]*xs[5], h0, True); mx.eval(o, hT); return o, hT
bwd_v3.FWD_P = 0; o2, h2 = outs(xs, h0)
for FP in (2, 4, 8):
    bwd_v3.FWD_P = FP; bwd_v3.install(4); o3, h3 = outs(xs, h0); g3 = grads(kern_fn, xs, cot, h0)
    print(f"fwd P={FP}: out rel {rel(o3,o2):.1e} h_out rel {rel(h3,h2):.1e}; grads vs ref:", " ".join(f"{n}={rel(a,b):.1e}" for n, a, b in zip(names, g3, g_ref)))
bwd_v3.FWD_P = 0

def med(fn, n=10, warm=3):
    for _ in range(warm): mx.eval(fn())
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); mx.eval(fn()); ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)

for (B, T, H) in [(16, 512, 4), (1, 512, 32), (4, 2048, 4)]:
    xs, cot, h0 = inputs(B, T, H, dt=mx.bfloat16)
    mx.eval(xs, cot, h0)
    line = f"B={B} T={T} H={H}:"
    for P, FP in ((0, 0), (4, 0), (4, 2), (4, 4), (4, 8)):
        bwd_v3.FWD_P = FP; bwd_v3.install(P)
        def f(r, w, k, v, kk, aa):
            out, _ = kern_fn(r, w, k, v, -kk, kk * aa, None, True)
            return (out.astype(mx.float32) * cot).sum()
        g = mx.compile(mx.grad(f, argnums=tuple(range(6))))
        ff = mx.compile(f)
        line += f"  {'v2' if P==0 else f'b{P}f{FP}'}={med(lambda: g(*xs)):.2f}/{med(lambda: ff(*xs)):.2f}"
    print(line + " ms (fwd+bwd / fwd)", flush=True)
bwd_v3.install(0)
