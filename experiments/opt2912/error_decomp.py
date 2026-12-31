"""Разбиение ошибки bf16 по точкам округления (30.12).

Вопрос: где именно bf16-путь (гибрид / чистый bf16-поток) теряет точность по сравнению с fp32.
Метод -- инъекция округления. Прямой проход x070 повторён здесь (_fwd) поверх модулей модели с
весами, поднятыми в fp32; без инъекций он обязан совпасть с model.loss в fp32 (проверяется).
Точка округления R(name, t): t -> bf16 -> fp32. Режимы:
  both -- округляется значение, и его градиент (как при хранении в bf16);
  fwd  -- только значение (straight-through: градиент проходит как есть);
  bwd  -- только градиент (значение точное).
Пол: "pgrad" -- градиенты параметров округлены к bf16 (это есть и в текущем пути: веса bf16).
Каждое плечо = пол + набор точек; метрика -- ||g - g_ref|| / ||g_ref|| по всей модели и по
группам параметров, и разность лосса. Точка обучена заранее (--warm шагов, текущий путь).
Плюс реальные пути модели (v3 по умолчанию, гибрид, чистый bf16) -- проверка, что инъекции
воспроизводят их ошибку.
"""
import argparse, json, math, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
import importlib
import rwkv_metal.model.rwkv7_x070 as X
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")
from rwkv_metal.kernel.wkv7 import wkv7
from rwkv_metal.pretrain.config import PretrainConfig
from rwkv_metal.pretrain.trainer import _make_step_simple
from rwkv_metal.model.x070_init import init_x070

p = argparse.ArgumentParser()
p.add_argument("--layers", type=int, default=24); p.add_argument("--dim", type=int, default=256)
p.add_argument("--vocab", type=int, default=16384); p.add_argument("--ctx", type=int, default=512)
p.add_argument("--batch", type=int, default=8); p.add_argument("--warm", type=int, default=300)
p.add_argument("--lr", type=float, default=1.5e-3); p.add_argument("--n_batches", type=int, default=4)
p.add_argument("--modes", nargs="+", default=["both"])
p.add_argument("--out", default="/tmp/opt2912/decomp.jsonl")
a = p.parse_args()
L, D, V, T, B = a.layers, a.dim, a.vocab, a.ctx, a.batch
H, S = D // 64, 64
z = np.load(f"/tmp/opt2912/ruslit{V // 1024}k.npz")
TR, VA = z["train"].astype(np.int32), z["val"].astype(np.int32)
cfg = PretrainConfig(n_layer=L, n_embd=D, vocab_size=V, head_size=64, ctx_len=T, batch_size=B,
                     lr=a.lr, resume=False, wandb=False)
rng = np.random.default_rng(7)
def batch(src):
    off = rng.integers(0, len(src) - T - 1, size=B)
    return (mx.array(np.stack([src[o:o + T] for o in off])), mx.array(np.stack([src[o + 1:o + T + 1] for o in off])))

# ── 1. обученная точка (текущий путь: v3, fp32-поток) ───────────────────────
CK.V3, X.CAST_WKV_OUTPUT, X.RESID_FP32 = True, False, False
mx.random.seed(0)
m = init_x070(X.RWKV7X070(cfg), seed=0); m.set_dtype("bfloat16")
opt = optim.AdamW(learning_rate=a.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.adam_eps)
step = _make_step_simple(m, opt, cfg)
t0 = time.time()
for s in range(a.warm):
    opt.learning_rate = a.lr * min(1.0, (s + 1) / 100)
    xb, yb = batch(TR); l, n = step(xb, yb); mx.eval(l, n)
warm_loss = l.item()
print(f"точка: {a.warm} шагов, лосс {warm_loss:.4f} ({time.time()-t0:.0f} с)", flush=True)
del step, opt; mx.clear_cache()
ref = X.RWKV7X070(cfg)
ref.update(tree_unflatten([(k, v.astype(mx.float32)) for k, v in tree_flatten(m.parameters())]))
mx.eval(ref.parameters())
evb = [batch(VA) for _ in range(a.n_batches)]

# ── 2. точки округления ──────────────────────────────────────────────────────
ACTIVE, MODE = set(), "both"

@mx.custom_function
def _round_grad(t):
    return t
@_round_grad.vjp
def _round_grad_vjp(primals, cot, out):
    return [cot.astype(mx.bfloat16).astype(cot.dtype)]

def R(name, t):
    if name not in ACTIVE:
        return t
    if MODE == "both":
        return t.astype(mx.bfloat16).astype(mx.float32)
    if MODE == "fwd":
        return t + mx.stop_gradient(t.astype(mx.bfloat16).astype(mx.float32) - t)
    return _round_grad(t)

NB = set()          # подблоки, посчитанные по-настоящему в bf16 (параметры -> bf16 внутри графа)
bf = mx.bfloat16

def P(name, t):
    """Параметр/вход подблока: в bf16, если подблок в NB."""
    return t.astype(bf) if name in NB else t

def lin(name, layer, x):
    if name in NB:
        y = x.astype(bf) @ layer.weight.astype(bf).T
        if "bias" in layer:
            y = y + layer.bias.astype(bf)
        return y
    return layer(x)

def F(name, t):
    """Выход подблока обратно в fp32 (как вход следующего fp32-подблока)."""
    return t.astype(mx.float32) if name in NB else t

def tmix(tm, x, v_first, li):
    Bb, Tt, _ = x.shape
    # лерпы сдвига
    xl = P("nb_lerp", x)
    xx = X._token_shift(xl) - xl
    xr, xw, xk, xv, xa, xg = (F("nb_lerp", xl + xx * P("nb_lerp", p_)) for p_ in
                              (tm.x_r, tm.x_w, tm.x_k, tm.x_v, tm.x_a, tm.x_g))
    # плотные проекции
    r = R("r", F("nb_proj", lin("nb_proj", tm.r_proj, xr))).reshape(Bb, Tt, H, S)
    k = R("k", F("nb_proj", lin("nb_proj", tm.k_proj, xk))).reshape(Bb, Tt, H, S)
    v = R("v", F("nb_proj", lin("nb_proj", tm.v_proj, xv))).reshape(Bb, Tt, H, S)
    # LoRA-ветви
    lo = lambda n, A, Bm, x_, act: F("nb_lora", lin("nb_lora", Bm, R("lora_mid", act(lin("nb_lora", A, x_)))))
    g = R("g", lo("g", tm.g_lora_A, tm.g_lora_B, xg, mx.sigmoid))
    a_ = R("a", F("nb_lora", mx.sigmoid(lin("nb_lora", tm.a_lora_B, R("lora_mid", lin("nb_lora", tm.a_lora_A, xa)))))).reshape(Bb, Tt, H, S)
    w = R("w", lo("w", tm.w_lora_A, tm.w_lora_B, xw, mx.tanh)).reshape(Bb, Tt, H, S)
    # нормировка kk и модуляция k
    kn = P("nb_kknorm", k)
    kk = R("kk", F("nb_kknorm", X.l2_norm(kn * P("nb_kknorm", tm.k_k))))
    km, am = P("nb_kmod", k), P("nb_kmod", a_)
    k = R("k_mod", F("nb_kmod", km * (1.0 + (am - 1.0) * P("nb_kmod", tm.k_a))))
    if li == 0:
        v_first = v
    else:
        vv = R("vv", F("nb_lora", mx.sigmoid(lin("nb_lora", tm.v_lora_B, R("lora_mid", lin("nb_lora", tm.v_lora_A, xv)))))).reshape(Bb, Tt, H, S)
        v = R("v_mix", v + (v_first - v) * vv)
    out, _ = wkv7(r, w, k, v, -kk, kk * a_, training=True, w_raw=True)
    out = R("wkv_out", out)
    # после WKV: ln_x, bonus, гейт, o_proj
    o = P("nb_post", out).reshape(Bb * Tt, H, S)
    o = mx.fast.layer_norm(o, None, None, 64e-5).reshape(Bb * Tt, D) * P("nb_post", tm.ln_x.weight) + P("nb_post", tm.ln_x.bias)
    o = R("ln_x", o.reshape(Bb, Tt, H, S))
    rq, kq2, vq = P("nb_post", r), P("nb_post", k), P("nb_post", v)
    bonus = (rq * kq2 * P("nb_post", tm.r_k)).sum(axis=-1, keepdims=True) * vq
    o = R("post", (o + bonus).reshape(Bb, Tt, D) * P("nb_post", g))
    return R("tmix_out", F("nb_post", lin("nb_post", tm.o_proj, o))), v_first

def cmix(cm, x):
    xl = P("nb_cmix", x)
    xx = X._token_shift(xl) - xl
    xk = xl + xx * P("nb_cmix", cm.x_k)
    hdn = R("cmix_hidden", nn.relu(R("cmix_key", lin("nb_cmix", cm.key, xk))) ** 2)
    return R("cmix_out", F("nb_cmix", lin("nb_cmix", cm.value, hdn)))

def fwd_loss(model, idx, tgt):
    x = R("resid", model.ln0(model.emb(idx)))
    v_first = None
    for li, blk in enumerate(model.blocks):
        h, v_first = tmix(blk.tmix, R("tmix_in", blk.ln1(x)), v_first, li)
        x = R("resid", x + h)
        x = R("resid", x + cmix(blk.cmix, R("cmix_in", blk.ln2(x))))
    lg = R("logits", F("nb_head", lin("nb_head", model.head, R("head_in", model.ln_out(x)))))
    Bb, Tt, Vv = lg.shape
    return nn.losses.cross_entropy(lg.reshape(Bb * Tt, Vv), tgt.reshape(Bb * Tt)).astype(mx.float32).mean()

def grads_inj(points, mode="both", pgrad=True, nb=()):
    global ACTIVE, MODE, NB
    ACTIVE, MODE, NB = set(points), mode, set(nb)
    lg = nn.value_and_grad(ref, lambda x, y: fwd_loss(ref, x, y))
    out = []
    for xb, yb in evb:
        loss, g = lg(xb, yb)
        g = {k: (v.astype(mx.bfloat16).astype(mx.float32) if pgrad else v) for k, v in tree_flatten(g)}
        mx.eval(loss, g); out.append((loss.item(), g))
    ACTIVE, NB = set(), set()
    return out

def grads_real(v3, cast, resid):
    CK.V3, X.CAST_WKV_OUTPUT, X.RESID_FP32 = v3, cast, resid
    lg = nn.value_and_grad(m, lambda x, y: m.loss(x, y).astype(mx.float32))
    out = []
    for xb, yb in evb:
        loss, g = lg(xb, yb)
        g = {k: v.astype(mx.float32) for k, v in tree_flatten(g)}
        mx.eval(loss, g); out.append((loss.item(), g))
    CK.V3, X.CAST_WKV_OUTPUT, X.RESID_FP32 = True, False, False
    return out

def pgroup(k):
    if k.startswith("emb"): return "emb"
    if k.startswith("head"): return "head"
    if ".ln" in k or k.startswith("ln"): return "norm"
    if ".tmix." in k:
        n = k.split(".tmix.")[1]
        if "lora" in n: return "tmix_lora"
        if n.endswith("_proj.weight"): return "tmix_proj"
        if n.startswith("x_"): return "tmix_lerp"
        return "tmix_head"          # k_k, k_a, r_k
    if ".cmix." in k: return "cmix"
    return "other"

def score(res, refres):
    per, tn, td, dl = {}, 0.0, 0.0, []
    lay = {}
    for (lr_, gr), (la, ga) in zip(refres, res):
        dl.append(la - lr_)
        for k in gr:
            num = float(((ga[k] - gr[k]) ** 2).sum()); den = float((gr[k] ** 2).sum())
            g_ = pgroup(k); n0, d0 = per.get(g_, (0.0, 0.0)); per[g_] = (n0 + num, d0 + den)
            if k.startswith("blocks."):
                i = int(k.split(".")[1]); n0, d0 = lay.get(i, (0.0, 0.0)); lay[i] = (n0 + num, d0 + den)
            tn += num; td += den
    out = {"total": math.sqrt(tn / td), "dloss": float(np.mean(dl))}
    out.update({g_: math.sqrt(n / max(d, 1e-30)) for g_, (n, d) in sorted(per.items())})
    le = [math.sqrt(lay[i][0] / max(lay[i][1], 1e-30)) for i in range(L)]
    out["layers_q1_med_q3"] = [float(np.percentile(le, q)) for q in (25, 50, 75)]
    out["layers_first_last_third"] = [float(np.mean(le[: L // 3])), float(np.mean(le[-L // 3:]))]
    return out

def emit(rec):
    rec.update(L=L, D=D, V=V, warm=a.warm, warm_loss=warm_loss)
    with open(a.out, "a") as f: f.write(json.dumps(rec) + "\n")
    s = rec["score"]
    print(f"{rec['arm']:34s} total {s['total']:.5f}  dloss {s['dloss']:+.6f}  " +
          "  ".join(f"{g_} {s[g_]:.4f}" for g_ in ("emb", "head", "norm", "tmix_proj", "tmix_lora", "tmix_lerp", "tmix_head", "cmix") if g_ in s) +
          f"  слои 1/3 {s['layers_first_last_third'][0]:.4f} -> 3/3 {s['layers_first_last_third'][1]:.4f}", flush=True)

# ── 3. эталон и проверка повтора прямого прохода ────────────────────────────
REF = grads_inj([], pgrad=False)
CK.V3, X.CAST_WKV_OUTPUT, X.RESID_FP32 = True, False, False
model_loss = [ref.loss(xb, yb).astype(mx.float32).item() for xb, yb in evb]
print("проверка повтора: |лосс _fwd - model.loss| в fp32 =", max(abs(r_[0] - ml) for r_, ml in zip(REF, model_loss)), flush=True)

emit({"arm": "real: v3 (текущий путь)", "score": score(grads_real(True, False, False), REF)})
emit({"arm": "real: гибрид", "score": score(grads_real(True, True, True), REF)})
emit({"arm": "real: чистый bf16-поток", "score": score(grads_real(True, True, False), REF)})
emit({"arm": "inj: пол (pgrad)", "score": score(grads_inj([]), REF)})

SUB = ["nb_lerp", "nb_proj", "nb_lora", "nb_kknorm", "nb_kmod", "nb_post", "nb_cmix", "nb_head"]
# гибрид = вход ветвей в bf16 (лерпы и проекции его и так получают), подблоки в bf16, выход WKV в bf16
emit({"arm": "nb: все подблоки + wkv_out (~гибрид)", "score": score(grads_inj(["wkv_out"], nb=SUB), REF)})
emit({"arm": "nb: + поток (~чистый bf16)", "score": score(grads_inj(["wkv_out", "resid"], nb=SUB), REF)})
for sb in SUB:
    emit({"arm": f"nb: только {sb}", "point": sb, "score": score(grads_inj([], nb=[sb]), REF)})
for sb in SUB:
    emit({"arm": f"nb: гибрид без {sb}", "point": "-" + sb, "score": score(grads_inj(["wkv_out"], nb=[q for q in SUB if q != sb]), REF)})
BRANCH = ["tmix_in", "r", "k", "v", "g", "a", "w", "kk", "k_mod", "vv", "v_mix", "lora_mid", "wkv_out", "ln_x", "post",
          "tmix_out", "cmix_in", "cmix_key", "cmix_hidden", "cmix_out", "head_in", "logits"]
emit({"arm": "inj: все точки (хранение в bf16)", "score": score(grads_inj(BRANCH), REF)})
emit({"arm": "inj: resid", "point": "resid", "score": score(grads_inj(["resid"]), REF)})
for mode in a.modes:
    for pt in BRANCH:
        emit({"arm": f"inj[{mode}]: {pt}", "mode": mode, "point": pt, "score": score(grads_inj([pt], mode), REF)})
print("ГОТОВО", flush=True)
