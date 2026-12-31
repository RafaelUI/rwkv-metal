"""Время fwd+bwd: v3 и варианты v4 (prefetch, spread), плечи чередуются в одном процессе."""
import sys, os, time, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx
import bwd_v4
from rwkv_metal.kernel.wkv7 import wkv7
ARMS = {"v3": None, "v4": (True, True, False), "u2": (True, True, True), "u2q0": (True, False, True), "u2nopf_q0": (False, False, True)}
for (B, T, H) in ((16, 512, 4), (1, 512, 32)):
    ks = mx.random.split(mx.random.key(1), 7)
    rnd = lambda i, s=1.0: (mx.random.normal((B, T, H, 64), key=ks[i]) * s).astype(mx.bfloat16)
    r, w, k, v = rnd(0), rnd(1), rnd(2, 0.3), rnd(3)
    kk = rnd(4); kk = (kk / mx.sqrt((kk.astype(mx.float32) ** 2).sum(-1, keepdims=True))).astype(mx.bfloat16)
    aa = mx.sigmoid(rnd(5)).astype(mx.bfloat16); cot = rnd(6).astype(mx.float32)
    mx.eval(r, w, k, v, kk, aa, cot)
    def f(r, w, k, v, kk, aa):
        o, _ = wkv7(r, w, k, v, -kk, kk * aa, training=True, w_raw=True)
        return (o.astype(mx.float32) * cot).sum()
    fns = {}
    for n, cfg in ARMS.items():
        if cfg is None: bwd_v4.uninstall()
        else: bwd_v4.PREFETCH[0], bwd_v4.SPREAD[0], bwd_v4.UNROLL2[0] = cfg; bwd_v4.install()
        fns[n] = mx.compile(mx.grad(f, argnums=(0, 1, 2, 3, 4, 5))); mx.eval(fns[n](r, w, k, v, kk, aa))
    bwd_v4.uninstall()
    names = list(fns); ts = {n: [] for n in names}
    for i in range(15):
        for n in names[i % len(names):] + names[:i % len(names)]:
            t0 = time.perf_counter(); mx.eval(fns[n](r, w, k, v, kk, aa)); ts[n].append((time.perf_counter() - t0) * 1000)
    m = {n: statistics.median(x) for n, x in ts.items()}
    print(f"B{B} T{T} H{H}: " + "  ".join(f"{n} {m[n]:.2f} ({m[n]/m['v3']:.2f})" for n in names), flush=True)
