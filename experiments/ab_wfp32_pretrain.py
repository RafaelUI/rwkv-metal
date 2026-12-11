"""A/B: влияет ли точность затухания w на pretrain с нуля (x070, bf16).

Плечи: "off" -- как сейчас (w округляется к bf16 перед ядром), "wk" -- W_IN_KERNEL
(w в fp32 внутри ядра; по числам то же, что W_FP32). Одинаковые сид, инициализация
и порядок батчей в плечах одного сида. Каждую обученную модель оцениваем на
отложенных окнах с обоими флагами (2×2). Лосс на окно -- в JSONL для stats/paired.

Данные: LooGLE longdep_qa (длинные документы, state-composition/data/loogle),
документы делятся на обучение/отложенные, World-токенизатор, словарь сжимается до
16384 самых частых токенов обучающей части (прочие -> 0). Кэш -- в --cache.

    python experiments/ab_wfp32_pretrain.py --out /tmp/abw/pt.jsonl --seeds 0 1 2
"""
import argparse, json, math, os, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

p = argparse.ArgumentParser()
p.add_argument("--data", default="~/Develop/state-composition/data/loogle/longdep_qa.jsonl")
p.add_argument("--cache", default="/tmp/abw/loogle16k.npz")
p.add_argument("--prep_only", action="store_true")
p.add_argument("--layers", type=int, default=12)
p.add_argument("--dim", type=int, default=256)
p.add_argument("--vocab", type=int, default=16384)
p.add_argument("--T", type=int, default=2048)
p.add_argument("--B", type=int, default=4)
p.add_argument("--steps", type=int, default=400)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--lr_min", type=float, default=1e-4)
p.add_argument("--warmup", type=int, default=40)
p.add_argument("--ckpt", type=int, default=0)
p.add_argument("--n_eval", type=int, default=128)
p.add_argument("--eval_T", type=int, nargs="+", default=[2048, 4096])
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--arms", nargs="+", default=["off", "wk"])
p.add_argument("--out", default="/tmp/abw/pt.jsonl")
a = p.parse_args()
a.data, a.cache = os.path.expanduser(a.data), os.path.expanduser(a.cache)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)


def prep():
    import rwkv_metal as rk
    docs = {}
    for line in open(a.data, encoding="utf-8"):
        r = json.loads(line)
        docs.setdefault(r["doc_id"], r["context"])
    keys = sorted(docs)
    rng = np.random.default_rng(1234)
    rng.shuffle(keys)
    n_val = max(1, len(keys) // 7)
    tok = rk.WorldTokenizer()
    enc = lambda ks: np.concatenate([np.array(tok.encode(docs[k].strip() + "\n\n"), dtype=np.int64) for k in ks])
    tr, va = enc(keys[n_val:]), enc(keys[:n_val])
    cnt = np.bincount(tr, minlength=65536)
    top = np.argsort(-cnt)[: a.vocab - 1]
    remap = np.zeros(65536, dtype=np.uint16)
    remap[top] = np.arange(1, a.vocab, dtype=np.uint16)
    tr16, va16 = remap[tr], remap[va]
    print(f"документы: обучение {len(keys)-n_val}, отложено {n_val}; токенов {len(tr)} / {len(va)}; "
          f"вне словаря {np.mean(tr16 == 0):.4f} / {np.mean(va16 == 0):.4f}", flush=True)
    np.savez(a.cache, train=tr16, val=va16)


if not os.path.exists(a.cache):
    prep()
if a.prep_only:
    raise SystemExit
z = np.load(a.cache)
TR, VA = z["train"].astype(np.int32), z["val"].astype(np.int32)

import rwkv_metal.model.rwkv7_x070 as X
from rwkv_metal.pretrain.config import PretrainConfig
from rwkv_metal.pretrain.trainer import _make_step_simple
from rwkv_metal.model.x070_init import init_x070

ev = {}
for T in a.eval_T:
    n = min(a.n_eval, (len(VA) - 1) // T)
    ev[T] = [(mx.array(VA[i*T:(i+1)*T])[None], mx.array(VA[i*T+1:(i+1)*T+1])[None]) for i in range(n)]
print("отложенные окна:", {T: len(v) for T, v in ev.items()}, flush=True)


def emit(rec):
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


def lr_at(s):
    if s < a.warmup:
        return a.lr * (s + 1) / a.warmup
    t = (s - a.warmup) / max(1, a.steps - a.warmup)
    return a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * min(1.0, t)))


def evaluate(m, in_kernel):
    X.W_IN_KERNEL = in_kernel
    res = {}
    for T, wins in ev.items():
        sc = []
        for x, y in wins:
            lg = m(x).astype(mx.float32)
            sc.append(nn.losses.cross_entropy(lg, y, reduction="mean").item())
        res[T] = sc
    return res


for seed in a.seeds:
    for arm in a.arms:
        X.W_IN_KERNEL = (arm == "wk")
        cfg = PretrainConfig(n_layer=a.layers, n_embd=a.dim, vocab_size=a.vocab, head_size=64,
                             ctx_len=a.T, batch_size=a.B, grad_checkpoint=bool(a.ckpt),
                             resume=False, wandb=False)
        mx.random.seed(seed)
        m = X.RWKV7X070(cfg)
        m._grad_ckpt = cfg.grad_checkpoint
        m = init_x070(m, seed=seed)
        m.set_dtype(cfg.dtype)
        opt = optim.AdamW(learning_rate=a.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.adam_eps,
                          weight_decay=cfg.weight_decay)
        step = _make_step_simple(m, opt, cfg)
        rng = np.random.default_rng(seed)
        t0, losses = time.time(), []
        for s in range(a.steps):
            opt.learning_rate = lr_at(s)
            off = rng.integers(0, len(TR) - a.T - 1, size=a.B)
            xb = np.stack([TR[o:o + a.T] for o in off]); yb = np.stack([TR[o + 1:o + a.T + 1] for o in off])
            loss, norm = step(mx.array(xb), mx.array(yb))
            mx.eval(loss, norm)
            losses.append(loss.item())
            if s % 100 == 0 or s == a.steps - 1:
                print(f"  сид {seed} {arm} шаг {s} лосс {losses[-1]:.4f} ({time.time()-t0:.0f} с)", flush=True)
        dt = time.time() - t0
        for in_kernel in (False, True):
            res = evaluate(m, in_kernel)
            for T, sc in res.items():
                emit({"arm": arm, "seed": seed, "eval_in_kernel": in_kernel, "T": T, "scores": sc,
                      "mean": float(np.mean(sc)), "train_last100": float(np.mean(losses[-100:])),
                      "train_secs": dt, "steps": a.steps})
                print(f"сид {seed} обучение {arm} ({dt:.0f} с), eval in_kernel={in_kernel} T{T}: "
                      f"{np.mean(sc):.5f}", flush=True)
        X.W_IN_KERNEL = False
        del m, opt, step
        mx.clear_cache()
print("ГОТОВО", flush=True)
