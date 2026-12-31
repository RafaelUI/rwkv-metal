"""v4 против v3 в одном процессе: побитное совпадение (fp32, bf16; w_raw/без; docs/без; P 2/4/8)
и время fwd+bwd, плечи чередуются. python check_v4.py [--time]"""
import sys, os, time, statistics, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mlx.core as mx
import bwd_v4
CK = bwd_v4.CK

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

def grads(B, T, H, dt, w_raw, docs, which):
    (bwd_v4.install if which == "v4" else bwd_v4.uninstall)()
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

bad = 0
for P in (4, 2, 8):
    CK.V3_BWD_P = P
    for dt in (mx.float32, mx.bfloat16):
        for w_raw in (True, False):
            for docs in (False, True):
                for (B, T, H) in ((2, 64, 2), (3, 48, 1)):
                    a = grads(B, T, H, dt, w_raw, docs, "v3"); b = grads(B, T, H, dt, w_raw, docs, "v4")
                    same = all(x.dtype == y.dtype and mx.array_equal(x, y).item() for x, y in zip(a, b))
                    if not same:
                        bad += 1
                        print("РАСХОЖДЕНИЕ", P, dt, w_raw, docs, (B, T, H),
                              [float(mx.abs(x.astype(mx.float32) - y.astype(mx.float32)).max()) for x, y in zip(a, b)])
CK.V3_BWD_P = 4
print("побитно:", "ВСЁ СОВПАЛО" if not bad else f"{bad} расхождений", flush=True)

if "--time" in sys.argv:
    from rwkv_metal.kernel.wkv7 import wkv7
    for (B, T, H) in ((16, 512, 4), (1, 512, 32), (4, 2048, 4), (8, 512, 4)):
        ks = mx.random.split(mx.random.key(1), 7)
        rnd = lambda i, s=1.0: (mx.random.normal((B, T, H, 64), key=ks[i]) * s).astype(mx.bfloat16)
        r, w, k, v = rnd(0), rnd(1), rnd(2, 0.3), rnd(3)
        kk = rnd(4); kk = (kk / mx.sqrt((kk.astype(mx.float32) ** 2).sum(-1, keepdims=True))).astype(mx.bfloat16)
        aa = mx.sigmoid(rnd(5)).astype(mx.bfloat16); cot = rnd(6).astype(mx.float32)
        mx.eval(r, w, k, v, kk, aa, cot)
        def f(r, w, k, v, kk, aa):
            o, _ = wkv7(r, w, k, v, -kk, kk * aa, training=True, w_raw=True)
            return (o.astype(mx.float32) * cot).sum()
        arms = {}
        for name, setup in (("v3", bwd_v4.uninstall), ("v4", lambda: (bwd_v4.install(), bwd_v4.PREFETCH.__setitem__(0, True))),
                            ("v4nopf", lambda: (bwd_v4.install(), bwd_v4.PREFETCH.__setitem__(0, False)))):
            setup(); arms[name] = mx.compile(mx.grad(f, argnums=(0, 1, 2, 3, 4, 5)))
            mx.eval(arms[name](r, w, k, v, kk, aa))
        bwd_v4.uninstall()
        ts = {n: [] for n in arms}
        for rnd_i in range(15):
            for n in (list(arms)[rnd_i % 3:] + list(arms)[:rnd_i % 3]):
                t0 = time.perf_counter(); mx.eval(arms[n](r, w, k, v, kk, aa)); ts[n].append((time.perf_counter() - t0) * 1000)
        m = {n: statistics.median(v) for n, v in ts.items()}
        print(f"B{B} T{T} H{H}: " + "  ".join(f"{n} {m[n]:.2f}" for n in m) + f"   v4/v3 {m['v4']/m['v3']:.3f}  nopf/v3 {m['v4nopf']/m['v3']:.3f}", flush=True)
