"""A/B качества pretrain с нуля: x070 12x256, словарь 16k, T512 B16, russian_literature.

Плечи (одинаковые сид, инициализация и порядок батчей внутри сида):
  base -- как сейчас (поток fp32 после WKV, обратное ядро v2);
  v3   -- только новое ядро (bwd v3 P=4, fwd авто): контроль шума переассоциации;
  new  -- выход WKV в тип модели (CAST_WKV_OUTPUT, весь поток bf16) + ядро v3.
Оценка: 256 отложенных окон T512, CE на fp32-логитах, каждая модель -- в обоих режимах
выполнения (cast_wkv 0/1). Пишет JSONL: кривые (лосс обучения по 50 шагов, val каждые 500) и
поокoнные лоссы в конце.
"""
import argparse, json, math, os, sys, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bwd_v3
import rwkv_metal.model.rwkv7_x070 as X
from rwkv_metal.pretrain.config import PretrainConfig
from rwkv_metal.pretrain.trainer import _make_step_simple
from rwkv_metal.model.x070_init import init_x070

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--arms", nargs="+", default=["base", "v3", "new"])
p.add_argument("--n_eval", type=int, default=256)
p.add_argument("--out", default="/tmp/opt2912/ab_quality.jsonl")
a = p.parse_args()
L, D, V, T, B = 12, 256, 16384, 512, 16
z = np.load("/tmp/opt2912/ruslit16k.npz")
TR, VA = z["train"].astype(np.int32), z["val"].astype(np.int32)
ev_x = mx.array(np.stack([VA[i * T:(i + 1) * T] for i in range(a.n_eval)]))
ev_y = mx.array(np.stack([VA[i * T + 1:(i + 1) * T + 1] for i in range(a.n_eval)]))

ARMS = {"base": dict(cast=False, P=0), "v3": dict(cast=False, P=4), "new": dict(cast=True, P=4)}

def set_arm(cast, P):
    X.CAST_WKV_OUTPUT = cast
    bwd_v3.FWD_P = -1 if P else 0
    bwd_v3.install(P)

def emit(rec):
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")

def evaluate(m):
    sc = []
    for i in range(0, a.n_eval, 16):
        lg = m(ev_x[i:i + 16]).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, ev_y[i:i + 16], reduction="none").mean(axis=1)
        mx.eval(ce); sc += ce.tolist()
    return sc

cfg0 = PretrainConfig(n_layer=L, n_embd=D, vocab_size=V, head_size=64, ctx_len=T, batch_size=B, resume=False, wandb=False)
def lr_at(s):
    if s < cfg0.warmup_steps:
        return cfg0.lr * (s + 1) / cfg0.warmup_steps
    t = min(1.0, (s - cfg0.warmup_steps) / max(1, a.steps - cfg0.warmup_steps))
    return cfg0.lr_min + 0.5 * (cfg0.lr - cfg0.lr_min) * (1 + math.cos(math.pi * t))

print(f"обучение {len(TR)/1e6:.1f}M токенов, окон оценки {a.n_eval}, lr {cfg0.lr}->{cfg0.lr_min} warmup {cfg0.warmup_steps}", flush=True)
for seed in a.seeds:
    for arm in a.arms:
        set_arm(**ARMS[arm])
        cfg = PretrainConfig(n_layer=L, n_embd=D, vocab_size=V, head_size=64, ctx_len=T, batch_size=B, resume=False, wandb=False)
        mx.random.seed(seed)
        m = init_x070(X.RWKV7X070(cfg), seed=seed)
        m.set_dtype(cfg.dtype)
        opt = optim.AdamW(learning_rate=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.adam_eps, weight_decay=cfg.weight_decay)
        step = _make_step_simple(m, opt, cfg)
        rng = np.random.default_rng(1000 + seed)
        t0, losses, curve = time.time(), [], []
        for s in range(a.steps):
            opt.learning_rate = lr_at(s)
            off = rng.integers(0, len(TR) - T - 1, size=B)
            xb = np.stack([TR[o:o + T] for o in off]); yb = np.stack([TR[o + 1:o + T + 1] for o in off])
            loss, norm = step(mx.array(xb), mx.array(yb))
            mx.eval(loss, norm)
            losses.append(loss.item())
            if (s + 1) % 50 == 0:
                curve.append([s + 1, float(np.mean(losses[-50:])), float(norm.item())])
            if (s + 1) % 500 == 0 and s + 1 < a.steps:
                vm = float(np.mean(evaluate(m)))
                emit({"kind": "val_mid", "arm": arm, "seed": seed, "step": s + 1, "val": vm})
                print(f"  сид {seed} {arm} шаг {s+1}: обучение {np.mean(losses[-50:]):.4f} val {vm:.4f} ({time.time()-t0:.0f} с)", flush=True)
        dt = time.time() - t0
        for cast in (False, True):
            X.CAST_WKV_OUTPUT = cast
            sc = evaluate(m)
            emit({"kind": "final", "arm": arm, "seed": seed, "eval_cast": cast, "scores": sc,
                  "mean": float(np.mean(sc)), "train_last100": float(np.mean(losses[-100:])),
                  "train_secs": dt, "steps": a.steps, "curve": curve})
            print(f"сид {seed} {arm}: {dt:.0f} с, eval cast_wkv={int(cast)}: {np.mean(sc):.5f}", flush=True)
        set_arm(**ARMS[arm])
        del m, opt, step
        mx.clear_cache()
print("ГОТОВО", flush=True)
