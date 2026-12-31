"""Шум или смещение? (30.12). ratio: 1 -- независимый шум по батчам, sqrt(N) -- одна и та же ошибка на каждом батче.

error_decomp на 24x256 показал: ошибка градиента сосредоточена в первой трети слоёв, вклады не
складываются (убрать источник -- бывает хуже), а чистый bf16-поток по этой метрике лучше гибрида,
хотя по качеству хуже. Значит метрика одного батча ловит чувствительность, а не причину.
Здесь:
 A. Порог чувствительности: fp32-эталон с мультипликативным шумом eps на входах ветвей
    (ln1/ln2/ln_out) -- как ошибка градиента зависит от eps (линейно -> обусловленность;
    насыщается уже на малых eps -> хаотичная чувствительность, метрика бессмысленна).
 B. Смещение против шума по N батчам: bias = ||mean(g - g_ref)|| / ||mean(g_ref)||;
    noise = rms по батчам ||g - g_ref|| / ||g_ref||; ratio = bias / (noise / sqrt(N)) --
    около 1 -> чистый шум, >> 1 -> систематика. Плюс масштаб: <g, g_ref> / ||g_ref||^2.
    И смещение лосса (среднее и с.к.о. среднего).
 C. Реальные пути: v3 (текущий), гибрид, гибрид с CE в fp32, гибрид с головой в fp32, чистый bf16.
Точка (300 шагов) сохраняется в /tmp/opt2912/point_*.safetensors и переиспользуется.
"""
import argparse, json, math, os, time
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
p.add_argument("--layers", type=int, default=24); p.add_argument("--dim", type=int, default=256)
p.add_argument("--vocab", type=int, default=16384); p.add_argument("--ctx", type=int, default=512)
p.add_argument("--batch", type=int, default=8); p.add_argument("--warm", type=int, default=300)
p.add_argument("--lr", type=float, default=1.5e-3); p.add_argument("--n_batches", type=int, default=16)
p.add_argument("--out", default="/tmp/opt2912/bias.jsonl")
a = p.parse_args()
L, D, V, T, B = a.layers, a.dim, a.vocab, a.ctx, a.batch
z = np.load(f"/tmp/opt2912/ruslit{V // 1024}k.npz")
TR, VA = z["train"].astype(np.int32), z["val"].astype(np.int32)
cfg = PretrainConfig(n_layer=L, n_embd=D, vocab_size=V, head_size=64, ctx_len=T, batch_size=B,
                     lr=a.lr, resume=False, wandb=False)
CK.V3, X.CAST_WKV_OUTPUT, X.RESID_FP32 = True, False, False
mx.random.seed(0)
m = init_x070(X.RWKV7X070(cfg), seed=0); m.set_dtype("bfloat16")
pt = f"/tmp/opt2912/point_{L}x{D}_v{V}_w{a.warm}.safetensors"
if os.path.exists(pt):
    m.load_weights(pt); print("точка загружена", pt, flush=True)
else:
    rng0 = np.random.default_rng(7)
    opt = optim.AdamW(learning_rate=a.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.adam_eps)
    step = _make_step_simple(m, opt, cfg)
    for s in range(a.warm):
        opt.learning_rate = a.lr * min(1.0, (s + 1) / 100)
        off = rng0.integers(0, len(TR) - T - 1, size=B)
        l, n = step(mx.array(np.stack([TR[o:o + T] for o in off])), mx.array(np.stack([TR[o + 1:o + T + 1] for o in off])))
        mx.eval(l, n)
    m.save_weights(pt); print(f"точка: {a.warm} шагов, лосс {l.item():.4f} -> {pt}", flush=True)
    del step, opt
ref = X.RWKV7X070(cfg)
ref.update(tree_unflatten([(k, v.astype(mx.float32)) for k, v in tree_flatten(m.parameters())]))
mx.eval(ref.parameters())
rng = np.random.default_rng(11)
evb = []
for _ in range(a.n_batches):
    off = rng.integers(0, len(VA) - T - 1, size=B)
    evb.append((mx.array(np.stack([VA[o:o + T] for o in off])), mx.array(np.stack([VA[o + 1:o + T + 1] for o in off]))))

TRUE_BRANCH = X._branch_in
def run(model, loss_fn, flags, noise=0.0, branch=None):
    CK.V3, X.CAST_WKV_OUTPUT, X.RESID_FP32 = flags
    ctr = [0]
    if noise:
        def noisy(y, ln):
            ctr[0] += 1
            return y * (1.0 + noise * mx.random.normal(y.shape, key=mx.random.key(ctr[0])).astype(y.dtype))
        X._branch_in = noisy
    elif branch is not None:
        X._branch_in = branch
    out = []
    try:
        for xb, yb in evb:
            ctr[0] = 0
            lg = nn.value_and_grad(model, lambda x, y: loss_fn(model, x, y))
            loss, g = lg(xb, yb)
            g = {k: v.astype(mx.float32) for k, v in tree_flatten(g)}
            mx.eval(loss, g); out.append((loss.item(), g))
    finally:
        X._branch_in = TRUE_BRANCH
        CK.V3, X.CAST_WKV_OUTPUT, X.RESID_FP32 = True, False, False
    return out

def loss_model(model, x, y):
    return model.loss(x, y).astype(mx.float32)
def loss_ce32(model, x, y):              # логиты, как их даёт модель, CE -- в fp32
    lg = model(x).astype(mx.float32)
    Bb, Tt, Vv = lg.shape
    return nn.losses.cross_entropy(lg.reshape(Bb * Tt, Vv), y.reshape(Bb * Tt)).mean()
def loss_head32(model, x, y):            # вход головы и голова в fp32, остальное -- как в гибриде
    h = model.body(x).astype(mx.float32)             # body уже привёл ln_out к bf16 -- подменяем ниже
    lg = h @ model.head.weight.astype(mx.float32).T
    Bb, Tt, Vv = lg.shape
    return nn.losses.cross_entropy(lg.reshape(Bb * Tt, Vv), y.reshape(Bb * Tt)).mean()

def group(k):
    if k.startswith("blocks."):
        i = int(k.split(".")[1]); return "L1/3" if i < L // 3 else ("L3/3" if i >= L - L // 3 else "L2/3")
    return "emb" if k.startswith("emb") else ("head" if k.startswith("head") else "other")

def stats(res, R):
    N = len(R)
    keys = list(R[0][1])
    out = {}
    for gname in ("all", "emb", "head", "L1/3", "L2/3", "L3/3"):
        ks = [k for k in keys if gname == "all" or group(k) == gname]
        def flat(gs): return mx.concatenate([gs[k].reshape(-1) for k in ks])
        refs = [flat(r[1]) for r in R]; arms = [flat(r_[1]) for r_ in res]
        diffs = [a_ - r_ for a_, r_ in zip(arms, refs)]
        # одна нормировка для шума и смещения: с.к. норма эталонного градиента по батчам
        ref_rms = math.sqrt(np.mean([float((r_ * r_).sum()) for r_ in refs]))
        noise = math.sqrt(np.mean([float((d * d).sum()) for d in diffs])) / ref_rms
        bias = float(mx.linalg.norm(sum(diffs) / N)) / ref_rms
        scale = float(np.mean([float((a_ * r_).sum() / (r_ * r_).sum()) for a_, r_ in zip(arms, refs)]))
        out[gname] = dict(noise=round(noise, 5), bias=round(bias, 5), ratio=round(bias / (noise / math.sqrt(N) + 1e-30), 2), ratio_max=round(math.sqrt(N), 2), scale=round(scale, 5))
    dl = [la - lr_ for (la, _), (lr_, _) in zip(res, R)]
    out["dloss"] = [round(float(np.mean(dl)), 6), round(float(np.std(dl) / math.sqrt(N)), 6)]
    return out

def emit(arm, st):
    with open(a.out, "a") as f: f.write(json.dumps({"arm": arm, "L": L, "D": D, "stats": st}) + "\n")
    print(f"{arm:28s} dloss {st['dloss'][0]:+.6f}±{st['dloss'][1]:.6f} | " + " | ".join(
        f"{g_} шум {st[g_]['noise']:.4f} смещ {st[g_]['bias']:.4f} (x{st[g_]['ratio']:.1f}) масш {st[g_]['scale']:.4f}"
        for g_ in ("all", "L1/3", "L3/3", "head")), flush=True)

t0 = time.time()
R = run(ref, loss_model, (True, False, False))
print(f"эталон fp32: {a.n_batches} батчей ({time.time()-t0:.0f} с)", flush=True)
for eps in (1e-6, 1e-5, 1e-4, 1e-3, 4e-3):
    emit(f"A: fp32 + шум {eps:g}", stats(run(ref, loss_model, (True, False, False), noise=eps), R))
emit("C: v3 (текущий)", stats(run(m, loss_model, (True, False, False)), R))
emit("C: гибрид", stats(run(m, loss_model, (True, True, True)), R))
emit("C: гибрид, CE в fp32", stats(run(m, loss_ce32, (True, True, True)), R))
def no_head_cast(y, ln):                 # вход головы не приводить, ветви -- как в гибриде
    return y if ln is m.ln_out else TRUE_BRANCH(y, ln)
emit("C: гибрид, голова в fp32", stats(run(m, loss_head32, (True, True, True), branch=no_head_cast), R))
emit("C: чистый bf16-поток", stats(run(m, loss_model, (True, True, False)), R))
print("ГОТОВО", flush=True)
