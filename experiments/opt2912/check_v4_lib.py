"""inputs/grads для сверок ядер WKV (общие для check_v4 и v3_dump)."""
import importlib
import numpy as np
import mlx.core as mx
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")

def inputs(B, T, H, dt, seed=0):
    mx.random.seed(seed)
    n = lambda s=1.0: mx.random.normal((B, T, H, 64)) * s
    r, k, v = n(0.5), n(0.5), n()
    kk = n(); kk = kk / mx.sqrt((kk * kk).sum(-1, keepdims=True) + 1e-12)
    a, b = -kk, kk * mx.sigmoid(n())
    w = n()                              # сырое затухание
    h = n(0.1)[:, :1].reshape(B, H, 64, 1) * mx.random.normal((B, H, 1, 64)) * 0.1
    cot, coth = n(), mx.random.normal((B, H, 64, 64))
    xs = [x.astype(dt) for x in (r, w, k, v, a, b)]
    return xs, h.astype(mx.float32), cot, coth

def grads(B, T, H, dt, w_raw, docs):
    xs, h, cot, coth = inputs(B, T, H, dt)
    if not w_raw:
        xs[1] = mx.exp(-0.606531 * mx.sigmoid(xs[1].astype(mx.float32))).astype(dt)
    fn = CK.make_wkv7_checkpoint_with_state(B, T, H, w_raw=w_raw, docs=docs)
    reset = None
    if docs:
        rs = np.random.RandomState(5); reset = mx.array((rs.rand(B, T // 16) < 0.3).astype(np.int32))
    def f(*a):
        out, ho = fn(*a, reset) if docs else fn(*a)
        return (out.astype(mx.float32) * cot).sum() + (ho * coth).sum()
    g = mx.grad(f, argnums=tuple(range(7)))(*xs, h)
    mx.eval(g)
    return g

