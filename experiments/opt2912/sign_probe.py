"""Масштаб шума SGD и доля перевёрнутых знаков градиента (для Adam решает знак координаты).
Точка -- сохранённая bias_probe. Эталон fp32 на 16 батчах; плечи v3 / гибрид / чистый bf16.
  sgd_noise: rms ||g_b - mean g|| / ||mean g|| (шум выборки батча, эталон);
  flip: доля координат, где знак плеча != знак эталона на том же батче; flip_w -- то же, взвешенное |g_ref|;
  flip_data: та же доля между эталонами двух РАЗНЫХ батчей (масштаб «естественного» несогласия)."""
import math, numpy as np
import mlx.core as mx, mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import importlib
import rwkv_metal.model.rwkv7_x070 as X
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")
from rwkv_metal.pretrain.config import PretrainConfig
L, D, V, T, B, N = 24, 256, 16384, 512, 8, 16
cfg = PretrainConfig(n_layer=L, n_embd=D, vocab_size=V, head_size=64, ctx_len=T, batch_size=B, resume=False, wandb=False)
m = X.RWKV7X070(cfg); m.set_dtype("bfloat16"); m.load_weights(f"/tmp/opt2912/point_{L}x{D}_v{V}_w300.safetensors")
ref = X.RWKV7X070(cfg); ref.update(tree_unflatten([(k, v.astype(mx.float32)) for k, v in tree_flatten(m.parameters())]))
VA = np.load("/tmp/opt2912/ruslit16k.npz")["val"].astype(np.int32)
rng = np.random.default_rng(11)
evb = []
for _ in range(N):
    off = rng.integers(0, len(VA) - T - 1, size=B)
    evb.append((mx.array(np.stack([VA[o:o + T] for o in off])), mx.array(np.stack([VA[o + 1:o + T + 1] for o in off]))))
def grads(model, flags):
    CK.V3, X.CAST_WKV_OUTPUT, X.RESID_FP32 = flags
    out = []
    for xb, yb in evb:
        _, g = nn.value_and_grad(model, lambda x, y: model.loss(x, y).astype(mx.float32))(xb, yb)
        g = {k: v.astype(mx.float32) for k, v in tree_flatten(g)}; mx.eval(g); out.append(g)
    CK.V3, X.CAST_WKV_OUTPUT, X.RESID_FP32 = True, False, False
    return out
def group(k):
    if k.startswith("blocks."):
        i = int(k.split(".")[1]); return "L1/3" if i < L // 3 else ("L3/3" if i >= L - L // 3 else "L2/3")
    return "emb" if k.startswith("emb") else ("head" if k.startswith("head") else "other")
G = ("L1/3", "L2/3", "L3/3", "head", "emb")
R = grads(ref, (True, False, False))
def flat(g, gname): return mx.concatenate([g[k].reshape(-1) for k in g if group(k) == gname])
line = "эталон: шум SGD (rms ||g_b - mean|| / ||mean||) " + " ".join(
    f"{gname} {math.sqrt(np.mean([float(((flat(r, gname) - sum(flat(q, gname) for q in R) / N) ** 2).sum()) for r in R])) / float(mx.linalg.norm(sum(flat(q, gname) for q in R) / N)):.2f}" for gname in G)
print(line, flush=True)
def flips(A, Bs, pairs):
    res = {}
    for gname in G:
        fr, fw = [], []
        for i, j in pairs:
            a_, b_ = flat(A[i], gname), flat(Bs[j], gname)
            nz = (b_ != 0)
            dis = (mx.sign(a_) != mx.sign(b_)) & nz
            fr.append(float(dis.sum() / nz.sum())); fw.append(float((mx.abs(b_) * dis).sum() / mx.abs(b_).sum()))
        res[gname] = (np.mean(fr), np.mean(fw))
    return res
def show(name, res):
    print(f"{name:26s} " + "  ".join(f"{g_} {res[g_][0]*100:5.2f}% (взв {res[g_][1]*100:5.2f}%)" for g_ in G), flush=True)
show("между батчами (данные)", flips(R, R, [(i, (i + 1) % N) for i in range(N)]))
for name, flags in (("v3 (текущий)", (True, False, False)), ("гибрид", (True, True, True)), ("чистый bf16", (True, True, False))):
    show(name, flips(grads(m, flags), R, [(i, i) for i in range(N)]))
print("ГОТОВО", flush=True)
