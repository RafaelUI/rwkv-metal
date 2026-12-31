"""A/B качества pretrain с нуля для произвольной формы: плечи base (как сейчас) и new
(ядро v3 + выход WKV в bf16), одинаковые сид, инициализация и порядок батчей внутри сида.
Оценка: --n_eval отложенных окон, каждая модель в своём режиме и в чужом. JSONL на каждый прогон."""
import argparse, json, math, os, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import importlib
import rwkv_metal.model.rwkv7_x070 as X
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")
from rwkv_metal.pretrain.config import PretrainConfig
from rwkv_metal.pretrain.trainer import _make_step_simple
from rwkv_metal.model.x070_init import init_x070

p = argparse.ArgumentParser()
p.add_argument("--layers", type=int, default=12); p.add_argument("--dim", type=int, default=256)
p.add_argument("--vocab", type=int, default=16384); p.add_argument("--ctx", type=int, default=512)
p.add_argument("--batch", type=int, default=16); p.add_argument("--steps", type=int, default=1500)
p.add_argument("--lr", type=float, default=1.5e-3); p.add_argument("--warmup", type=int, default=200)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
p.add_argument("--arms", nargs="+", default=["base", "new"])
p.add_argument("--n_eval", type=int, default=256)
p.add_argument("--val_every", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()
L, D, V, T, B = a.layers, a.dim, a.vocab, a.ctx, a.batch
z = np.load(f"/tmp/opt2912/ruslit{V // 1024}k.npz")
TR, VA = z["train"].astype(np.int32), z["val"].astype(np.int32)
ev_x = mx.array(np.stack([VA[i * T:(i + 1) * T] for i in range(a.n_eval)]))
ev_y = mx.array(np.stack([VA[i * T + 1:(i + 1) * T + 1] for i in range(a.n_eval)]))
ARMS = {"base": (False, False, False), "v3": (True, False, False), "rste": (True, False, False), "rbwd": (True, False, False), "rboth": (True, False, False), "new": (True, True, False), "hyb": (True, True, True)}
# остаток гибрида (01.01): (HEAD_FP32, LNX_FP32) поверх плеча hyb
EXTRA = {"hyb_hf": (True, False), "hyb_lx": (False, True), "hyb_both": (True, True)}
for _k in EXTRA: ARMS[_k] = ARMS["hyb"]
LR_MIN = 1e-4

# ── «rste» (31.12): решающая проверка механизма поглощения. Счёт -- как в v3 (fp32-поток), но
# сумма потока после каждого сложения ОКРУГЛЯЕТСЯ к bf16 только в прямом проходе
# (straight-through: градиент проходит точным). Если потеря чистого bf16 (+0.014) -- от стирания
# вклада ветвей в потоке, это плечо обязано её воспроизвести.
_ORIG_BLOCK_CALL = X.RWKVBlock.__call__
RSTE = [False]          # False | "rste" (округлить значение) | "rbwd" (только градиент) | "rboth" (оба)
@mx.custom_function
def _ground(t):
    return t
@_ground.vjp
def _ground_vjp(primals, cot, out):
    return [cot.astype(mx.bfloat16).astype(cot.dtype)]
def _ste(t):
    if RSTE[0] == "rbwd":
        return _ground(t)
    if RSTE[0] == "rboth":
        return t.astype(mx.bfloat16).astype(t.dtype)
    return t + mx.stop_gradient(t.astype(mx.bfloat16).astype(t.dtype) - t)
def _block_call(self, x, v_first, h_in=None, mask=None, tmix_prev=None, cmix_prev=None,
                end_idx=None, return_state=False, doc_start=None):
    if not RSTE[0] or any(z is not None for z in (h_in, mask, tmix_prev, cmix_prev, end_idx, doc_start)) or return_state \
            or self.get("state0") is not None:
        return _ORIG_BLOCK_CALL(self, x, v_first, h_in=h_in, mask=mask, tmix_prev=tmix_prev, cmix_prev=cmix_prev,
                                end_idx=end_idx, return_state=return_state, doc_start=doc_start)
    h, v_first = self.tmix(self.ln1(x), v_first)
    x = _ste(x + h)
    x = _ste(x + self.cmix(self.ln2(x)))
    return x, v_first
X.RWKVBlock.__call__ = _block_call

def lr_at(s):
    if s < a.warmup:
        return a.lr * (s + 1) / a.warmup
    t = min(1.0, (s - a.warmup) / max(1, a.steps - a.warmup))
    return LR_MIN + 0.5 * (a.lr - LR_MIN) * (1 + math.cos(math.pi * t))

def emit(rec):
    rec.update(L=L, D=D, V=V, T=T, B=B)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")

def evaluate(m):
    sc = []
    for i in range(0, a.n_eval, 8):
        lg = m(ev_x[i:i + 8]).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, ev_y[i:i + 8], reduction="none").mean(axis=1)
        mx.eval(ce); sc += ce.tolist()
    return sc

print(f"L{L} D{D} V{V} T{T} B{B}: {a.steps} шагов, lr {a.lr}, сиды {a.seeds}", flush=True)
for seed in a.seeds:
    for arm in a.arms:
        CK.V3, X.CAST_WKV_OUTPUT, X.RESID_FP32 = ARMS[arm]
        X.HEAD_FP32, X.LNX_FP32 = EXTRA.get(arm, (False, False))
        RSTE[0] = arm if arm in ("rste", "rbwd", "rboth") else False
        cfg = PretrainConfig(n_layer=L, n_embd=D, vocab_size=V, head_size=64, ctx_len=T, batch_size=B,
                             lr=a.lr, resume=False, wandb=False)
        mx.random.seed(seed)
        m = init_x070(X.RWKV7X070(cfg), seed=seed); m.set_dtype(cfg.dtype)
        opt = optim.AdamW(learning_rate=a.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.adam_eps, weight_decay=cfg.weight_decay)
        step = _make_step_simple(m, opt, cfg)
        rng = np.random.default_rng(1000 + seed)
        t0, losses, curve, bad = time.time(), [], [], 0
        for s in range(a.steps):
            opt.learning_rate = lr_at(s)
            off = rng.integers(0, len(TR) - T - 1, size=B)
            xb = np.stack([TR[o:o + T] for o in off]); yb = np.stack([TR[o + 1:o + T + 1] for o in off])
            loss, norm = step(mx.array(xb), mx.array(yb)); mx.eval(loss, norm)
            lv = loss.item(); losses.append(lv); bad += int(not math.isfinite(lv))
            if (s + 1) % 50 == 0:
                curve.append([s + 1, float(np.mean(losses[-50:])), float(norm.item())])
            if a.val_every and (s + 1) % a.val_every == 0 and s + 1 < a.steps:
                vm = float(np.mean(evaluate(m)))
                emit({"kind": "val_mid", "arm": arm, "seed": seed, "step": s + 1, "val": vm})
                print(f"  сид {seed} {arm} шаг {s+1}: val {vm:.4f}", flush=True)
            if (s + 1) % 500 == 0:
                print(f"  сид {seed} {arm} шаг {s+1}: обучение {np.mean(losses[-50:]):.4f} норма {norm.item():.2f} ({time.time()-t0:.0f} с)", flush=True)
        dt = time.time() - t0
        own = ARMS[arm][1]
        for cast in (own, not own):
            X.CAST_WKV_OUTPUT = cast
            sc = evaluate(m)
            emit({"kind": "final", "arm": arm, "seed": seed, "eval_cast": cast, "own": cast == own, "scores": sc,
                  "mean": float(np.mean(sc)), "train_last100": float(np.mean(losses[-100:])), "nonfinite": bad,
                  "train_secs": dt, "steps": a.steps, "curve": curve})
            print(f"сид {seed} {arm}: {dt:.0f} с, eval cast={int(cast)}: {np.mean(sc):.5f}", flush=True)
        del m, opt, step
        mx.clear_cache()
CK.V3, X.CAST_WKV_OUTPUT, X.RESID_FP32 = False, False, False
X.HEAD_FP32 = X.LNX_FP32 = False
print("ГОТОВО", flush=True)
