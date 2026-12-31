"""Точность градиента по плечам против fp32-эталона на обученной точке (не на инициализации).

1. --warm шагов обучения в режиме base (bf16, как сейчас) на корпусе -- точка, где модель
   уже чему-то научилась.
2. Эталон: те же (округлённые к bf16) веса, поднятые в fp32, весь счёт в fp32.
3. Плечи base / new (bf16-веса; new = ядро v3 + выход WKV в bf16): градиенты на тех же батчах.
Метрика: ||g - g_ref|| / ||g_ref|| -- по всей модели, по эмбеддингу, по голове и по каждому слою
(печатаются первый, средний, последний и худший слой), плюс лосс. Вопрос: насколько new дальше
от эталона, чем base, и растёт ли разрыв с глубиной / словарём / шириной.
"""
import argparse, json, math
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
import importlib
import rwkv_metal.model.rwkv7_x070 as X
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")
from rwkv_metal.pretrain.config import PretrainConfig
from rwkv_metal.pretrain.trainer import _make_step_simple
from rwkv_metal.model.x070_init import init_x070

p = argparse.ArgumentParser()
p.add_argument("--layers", type=int, default=12); p.add_argument("--dim", type=int, default=256)
p.add_argument("--vocab", type=int, default=16384); p.add_argument("--ctx", type=int, default=512)
p.add_argument("--batch", type=int, default=16); p.add_argument("--warm", type=int, default=300)
p.add_argument("--lr", type=float, default=1.5e-3); p.add_argument("--n_batches", type=int, default=3)
a = p.parse_args()
z = np.load(f"/tmp/opt2912/ruslit{a.vocab // 1024}k.npz")
TR, VA = z["train"].astype(np.int32), z["val"].astype(np.int32)
L, D, V, T, B = a.layers, a.dim, a.vocab, a.ctx, a.batch
cfg = PretrainConfig(n_layer=L, n_embd=D, vocab_size=V, head_size=64, ctx_len=T, batch_size=B,
                     lr=a.lr, resume=False, wandb=False)
rng = np.random.default_rng(7)
def batch(src):
    off = rng.integers(0, len(src) - T - 1, size=B)
    return (mx.array(np.stack([src[o:o + T] for o in off])), mx.array(np.stack([src[o + 1:o + T + 1] for o in off])))

CK.V3, X.CAST_WKV_OUTPUT = False, False
mx.random.seed(0)
m = init_x070(X.RWKV7X070(cfg), seed=0); m.set_dtype("bfloat16")
opt = optim.AdamW(learning_rate=a.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.adam_eps)
step = _make_step_simple(m, opt, cfg)
for s in range(a.warm):
    opt.learning_rate = a.lr * min(1.0, (s + 1) / 100)
    xb, yb = batch(TR); l, n = step(xb, yb); mx.eval(l, n)
warm_loss = l.item()
params_bf16 = dict(tree_flatten(m.parameters()))
del step, opt
mx.clear_cache()

def grads_of(model, xb, yb):
    lg = nn.value_and_grad(model, lambda x, y: model.loss(x, y).astype(mx.float32))
    loss, g = lg(xb, yb)
    g = {k: v.astype(mx.float32) for k, v in tree_flatten(g)}
    mx.eval(loss, g)
    return loss.item(), g

ref_model = X.RWKV7X070(cfg)
ref_model.update(tree_unflatten([(k, v.astype(mx.float32)) for k, v in params_bf16.items()]))
evb = [batch(VA) for _ in range(a.n_batches)]

def run(arm):
    if arm == "ref":
        CK.V3, X.CAST_WKV_OUTPUT = False, False; mod = ref_model
    else:
        CK.V3, X.CAST_WKV_OUTPUT = (False, False) if arm == "base" else (True, True); mod = m
        X.RESID_FP32 = arm.startswith("hyb")
        X.HEAD_FP32 = arm in ("hyb_hf", "hyb_both"); X.LNX_FP32 = arm in ("hyb_lx", "hyb_both")
    out = [grads_of(mod, xb, yb) for xb, yb in evb]
    CK.V3, X.CAST_WKV_OUTPUT, X.RESID_FP32 = False, False, False
    X.HEAD_FP32 = X.LNX_FP32 = False
    return out

ARMS = ("base", "new", "hyb", "hyb_hf", "hyb_lx", "hyb_both")
R = {arm: run(arm) for arm in ("ref",) + ARMS}

def group(k):
    if k.startswith("blocks."):
        return int(k.split(".")[1])
    return "emb" if k.startswith("emb") else ("head" if k.startswith("head") else "other")

res = {"L": L, "D": D, "V": V, "T": T, "B": B, "warm": a.warm, "warm_loss": round(warm_loss, 4)}
for arm in ARMS:
    tot_num = tot_den = 0.0
    per = {}
    dl = []
    for (lr_, gr), (la, ga) in zip(R["ref"], R[arm]):
        dl.append(la - lr_)
        for k in gr:
            num = float(((ga[k] - gr[k]) ** 2).sum()); den = float((gr[k] ** 2).sum())
            g_ = group(k); n0, d0 = per.get(g_, (0.0, 0.0)); per[g_] = (n0 + num, d0 + den)
            tot_num += num; tot_den += den
    rel = {g_: math.sqrt(n / max(d, 1e-30)) for g_, (n, d) in per.items()}
    layers = [rel[i] for i in range(L)]
    res[arm] = dict(total=round(math.sqrt(tot_num / tot_den), 5), emb=round(rel["emb"], 5), head=round(rel["head"], 5),
                    first=round(layers[0], 5), mid=round(layers[L // 2], 5), last=round(layers[-1], 5),
                    worst=round(max(layers), 5), worst_layer=int(np.argmax(layers)),
                    dloss=round(float(np.mean(dl)), 6))
print("GRAD " + json.dumps(res), flush=True)
