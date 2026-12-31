"""Разбивка одного блока x070 (bf16-поток, ядро v3 P=4): fwd+bwd по частям, B16 T512 D256."""
import sys, os, time, statistics
import mlx.core as mx, mlx.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bwd_v3; bwd_v3.install(4)
import rwkv_metal.model.rwkv7_x070 as X
X.CAST_WKV_OUTPUT = True
from rwkv_metal.pretrain.config import PretrainConfig
from rwkv_metal.model.x070_init import init_x070
B, T, D = 16, 512, 256
cfg = PretrainConfig(n_layer=2, n_embd=D, vocab_size=1024, head_size=64, ctx_len=T, batch_size=B, resume=False, wandb=False)
m = init_x070(X.RWKV7X070(cfg), seed=0); m.set_dtype("bfloat16")
blk = m.blocks[1]
x = (mx.random.normal((B, T, D)) * 0.5).astype(mx.bfloat16); vf = (mx.random.normal((B, T, 4, 64))).astype(mx.bfloat16)
c = mx.random.normal((B, T, D)).astype(mx.bfloat16); mx.eval(x, vf, c)
def med(fn, n=20, warm=5):
    for _ in range(warm): mx.eval(fn())
    ts=[]
    for _ in range(n):
        t0=time.perf_counter(); mx.eval(fn()); ts.append((time.perf_counter()-t0)*1000)
    return statistics.median(ts)
def vg(mod, f):
    lv = nn.value_and_grad(mod, lambda x: (f(x).astype(mx.float32) * c).sum())
    st = [mod.state]
    g = mx.compile(lambda x: lv(x), inputs=st, outputs=st)
    return med(lambda: g(x))
res = {}
res["block"] = vg(blk, lambda x: blk(x, vf)[0])
res["tmix"] = vg(blk.tmix, lambda x: blk.tmix(x, vf)[0])
res["cmix"] = vg(blk.cmix, lambda x: blk.cmix(x))
orig = X.wkv7
X.wkv7 = lambda r, w, k, v, a, b, **kw: ((r.astype(mx.float32) * k + v + 1e-3 * (w + a + b)), None)
res["tmix_fakewkv"] = vg(blk.tmix, lambda x: blk.tmix(x, vf)[0])
X.wkv7 = orig
# голые матмулы блока: 4 DxD + D->4D + 4D->D
Ws = [(mx.random.normal((D, D))*0.05).astype(mx.bfloat16) for _ in range(4)] + [(mx.random.normal((4*D, D))*0.05).astype(mx.bfloat16), (mx.random.normal((D, 4*D))*0.05).astype(mx.bfloat16)]
mx.eval(Ws)
def mm(ws, x):
    y = sum((x @ w.T) for w in ws[:4])
    return y + (nn.relu(x @ ws[4].T) ** 2) @ ws[5].T
g = mx.compile(mx.grad(lambda ws, x: (mm(ws, x).astype(mx.float32) * c).sum(), argnums=(0, 1)))
res["dense_matmuls_only"] = med(lambda: g(Ws, x))
gflop = 6 * B * T * (4 * D * D + 8 * D * D) / 1e9
for k, v in res.items():
    print(f"  {k:20s} {v:7.2f} ms")
print(f"  плотные матмулы: {gflop:.1f} GFLOP -> {gflop/res['dense_matmuls_only']:.2f} TFLOP/s")
