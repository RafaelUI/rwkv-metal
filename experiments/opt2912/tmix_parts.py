"""tmix x070 без WKV (заглушка), по частям: что стоит вне плотных матмулов. bf16, B16 T512 D256."""
import sys, os, time, statistics
import mlx.core as mx, mlx.nn as nn
import rwkv_metal.model.rwkv7_x070 as X
from rwkv_metal.pretrain.config import PretrainConfig
from rwkv_metal.model.x070_init import init_x070
B, T, D, H, S = 16, 512, 256, 4, 64
cfg = PretrainConfig(n_layer=2, n_embd=D, vocab_size=1024, head_size=64, ctx_len=T, batch_size=B, resume=False, wandb=False)
m = init_x070(X.RWKV7X070(cfg), seed=0); m.set_dtype("bfloat16")
tm = m.blocks[1].tmix
x = (mx.random.normal((B, T, D)) * 0.5).astype(mx.bfloat16); vf = mx.random.normal((B, T, H, S)).astype(mx.bfloat16)
c = mx.random.normal((B, T, D)).astype(mx.bfloat16); mx.eval(x, vf, c)
def med(fn, n=20, warm=5):
    for _ in range(warm): mx.eval(fn())
    ts=[]
    for _ in range(n):
        t0=time.perf_counter(); mx.eval(fn()); ts.append((time.perf_counter()-t0)*1000)
    return statistics.median(ts)

def tmix(self, x, v_first, off=()):
    xx = X._token_shift(x) - x
    if "lerp" in off:
        xr = xw = xk = xv = xa = xg = x
    else:
        xr = x + xx * self.x_r; xw = x + xx * self.x_w; xk = x + xx * self.x_k
        xv = x + xx * self.x_v; xa = x + xx * self.x_a; xg = x + xx * self.x_g
    r = self.r_proj(xr).reshape(B, T, H, S); k = self.k_proj(xk).reshape(B, T, H, S); v = self.v_proj(xv).reshape(B, T, H, S)
    if "lora" in off:
        g = mx.sigmoid(xg); a = mx.sigmoid(xa).reshape(B, T, H, S); w = xw.reshape(B, T, H, S); vv = mx.sigmoid(xv).reshape(B, T, H, S)
    else:
        g = self.g_lora_B(mx.sigmoid(self.g_lora_A(xg)))
        a = mx.sigmoid(self.a_lora_B(self.a_lora_A(xa))).reshape(B, T, H, S)
        w = self.w_lora_B(mx.tanh(self.w_lora_A(xw))).reshape(B, T, H, S)
        vv = mx.sigmoid(self.v_lora_B(self.v_lora_A(xv))).reshape(B, T, H, S)
    if "kk" in off:
        kk = k
    else:
        kk = X.l2_norm(k * self.k_k); k = k * (1.0 + (a - 1.0) * self.k_a)
    v = v + (v_first - v) * vv
    out = (r * k + v + 1e-3 * (w + kk + kk * a))      # заглушка WKV, bf16
    if "gn" not in off:
        out = self.ln_x(out.reshape(B * T, D)).reshape(B, T, H, S)
    if "bonus" not in off:
        out = out + (r * k * self.r_k).sum(axis=-1, keepdims=True) * v
    out = out.reshape(B, T, D)
    return self.o_proj(out * g)

def run(off):
    lv = nn.value_and_grad(tm, lambda x: (tmix(tm, x, vf, off).astype(mx.float32) * c).sum())
    st = [tm.state]
    g = mx.compile(lambda x: lv(x), inputs=st, outputs=st)
    return med(lambda: g(x))
base = run(())
print(f"  полный tmix (заглушка WKV): {base:6.2f} ms")
for off in (("lora",), ("lerp",), ("kk",), ("gn",), ("bonus",), ("lora", "lerp", "kk", "gn", "bonus")):
    t = run(off)
    print(f"  без {'+'.join(off):26s}: {t:6.2f} ms  (часть стоит {base - t:5.2f})")
# только LoRA-матмулы: 4 пары A(D->r), B(r->D)
ranks = m.ranks
As = [(mx.random.normal((ranks[k], D))*0.05).astype(mx.bfloat16) for k in "wavg"]
Bs = [(mx.random.normal((D, ranks[k]))*0.05).astype(mx.bfloat16) for k in "wavg"]
mx.eval(As, Bs)
gl = mx.compile(mx.grad(lambda As, Bs, x: (sum(((x @ A.T) @ Bb.T) for A, Bb in zip(As, Bs)).astype(mx.float32) * c).sum(), argnums=(0, 1, 2)))
print(f"  4 LoRA-пары голыми матмулами: {med(lambda: gl(As, Bs, x)):6.2f} ms; ранги {ranks}")
