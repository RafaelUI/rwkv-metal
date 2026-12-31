"""Разбивка шага pretrain x070 по частям (MLX 0.33, bf16).

Меряет отдельно: полный скомпилированный шаг; WKV fwd+bwd (той же формы);
голову + CE fwd+bwd; AdamW update; шаг модели с WKV, заменённым дешёвой заглушкой.
Каждый замер -- медиана из повторов.
"""
import argparse, time, statistics
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from rwkv_metal.pretrain.config import PretrainConfig
from rwkv_metal.pretrain.trainer import _make_step_simple
from rwkv_metal.model.rwkv7_x070 import RWKV7X070
from rwkv_metal.model.x070_init import init_x070
import rwkv_metal.model.rwkv7_x070 as X
from rwkv_metal.kernel.wkv7 import wkv7

p = argparse.ArgumentParser()
p.add_argument("--layers", type=int, default=12)
p.add_argument("--dim", type=int, default=256)
p.add_argument("--vocab", type=int, default=16384)
p.add_argument("--ctx", type=int, default=512)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--n", type=int, default=12)
p.add_argument("--cast_wkv", type=int, default=0)
p.add_argument("--only_wkv", type=int, default=0)
a = p.parse_args()

X.CAST_WKV_OUTPUT = bool(a.cast_wkv)
L, D, V, T, B = a.layers, a.dim, a.vocab, a.ctx, a.batch
H, S = D // 64, 64
N = B * T


def med(fn, n=a.n, warm=3):
    for _ in range(warm):
        mx.eval(fn())
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        mx.eval(fn())
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


cfg = PretrainConfig(n_layer=L, n_embd=D, vocab_size=V, head_size=64, ctx_len=T,
                     batch_size=B, resume=False, wandb=False)


def build():
    mx.random.seed(0)
    m = RWKV7X070(cfg)
    m = init_x070(m, seed=0)
    m.set_dtype(cfg.dtype)
    o = optim.AdamW(learning_rate=1e-3, betas=(cfg.beta1, cfg.beta2), eps=cfg.adam_eps,
                    weight_decay=cfg.weight_decay)
    return m, o


rng = np.random.default_rng(0)
xy = rng.integers(0, V, size=(B, T + 1)).astype(np.int32)
x, y = mx.array(xy[:, :-1]), mx.array(xy[:, 1:])
res = {}


ks = mx.random.split(mx.random.key(1), 7)
def rnd(i, scale=1.0):
    return (mx.random.normal((B, T, H, S), key=ks[i]) * scale).astype(mx.bfloat16)
r_, w_, k_, v_ = rnd(0), rnd(1), rnd(2, 0.3), rnd(3)
kk = rnd(4); kk = (kk / mx.sqrt((kk.astype(mx.float32) ** 2).sum(-1, keepdims=True))).astype(mx.bfloat16)
aa = mx.sigmoid(rnd(5)).astype(mx.bfloat16)
cot = rnd(6).astype(mx.float32)
mx.eval(r_, w_, k_, v_, kk, aa, cot)

def wkv_loss(r, w, k, v, kk, aa):
    out, _ = wkv7(r, w, k, v, -kk, kk * aa, training=True, w_raw=True)
    return (out.astype(mx.float32) * cot).sum()

wkv_fwd = mx.compile(wkv_loss)
wkv_vg = mx.compile(mx.value_and_grad(wkv_loss, argnums=(0, 1, 2, 3, 4, 5)))
res["wkv_fwd_x1"] = med(lambda: wkv_fwd(r_, w_, k_, v_, kk, aa))
res["wkv_fwdbwd_x1"] = med(lambda: wkv_vg(r_, w_, k_, v_, kk, aa))
if a.only_wkv:
    print(res); raise SystemExit
m, o = build()
step = _make_step_simple(m, o, cfg)
res["full_step"] = med(lambda: step(x, y))
fwd = mx.compile(lambda x, y: m.loss(x, y))
res["forward_loss"] = med(lambda: fwd(x, y))

h = (mx.random.normal((N, D)) * 0.5).astype(mx.bfloat16)
W = (mx.random.normal((V, D)) * 0.02).astype(mx.bfloat16)
t = y.reshape(N)
mx.eval(h, W)
def head_loss(h, W):
    return nn.losses.cross_entropy(h @ W.T, t).astype(mx.float32).mean()
head_vg = mx.compile(mx.value_and_grad(head_loss, argnums=(0, 1)))
res["head_ce_fwdbwd"] = med(lambda: head_vg(h, W))

m2, o2 = build()
g = tree_map(lambda p: p * 1e-3, m2.trainable_parameters()); mx.eval(g)
state2 = [m2.state, o2.state]
def upd(g):
    gg, nrm = optim.clip_grad_norm(g, max_norm=1.0)
    o2.update(m2, gg)
    return nrm
upd_c = mx.compile(upd, inputs=state2, outputs=state2)
res["adamw_clip"] = med(lambda: [upd_c(g), m2.state, o2.state])

orig = X.wkv7
def fake_wkv(r, w, k, v, a_, b_, training=True, w_raw=False, **kw):
    out = (r.astype(mx.float32) * k + v + 1e-3 * (w + a_ + b_))
    return out, None
X.wkv7 = fake_wkv
m3, o3 = build()
step3 = _make_step_simple(m3, o3, cfg)
res["full_step_fakewkv"] = med(lambda: step3(x, y))
X.wkv7 = orig

print(f"CONFIG L={L} D={D} V={V} T={T} B={B} mlx={mx.__version__}")
for k_, v_ in res.items():
    print(f"  {k_:22s} {v_:8.1f} ms")
wt = res["wkv_fwdbwd_x1"] * L
print(f"  -> WKV fwd+bwd x{L}: {wt:8.1f} ms ({100*wt/res['full_step']:.0f}% шага)")
print(f"  -> шаг без WKV: {res['full_step_fakewkv']:8.1f} ms; разница {res['full_step']-res['full_step_fakewkv']:.1f}")
print(f"  -> голова+CE {100*res['head_ce_fwdbwd']/res['full_step']:.0f}% шага; AdamW {100*res['adamw_clip']/res['full_step']:.0f}%")
