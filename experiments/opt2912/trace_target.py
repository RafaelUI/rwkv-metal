"""Процесс-мишень для Instruments (Metal GPU Counters через Attach).
По умолчанию ~15-20 с работы (20 шагов 12x256): полная трасса 2 мин -- ~50 ГБ ОЗУ и диска.

Печатает PID, ждёт --wait секунд (успеть подключиться), затем крутит шаги pretrain x070
--steps раз и печатает мс на шаг. Ядро: --v3 1 (новое) / 0 (прежнее v2).

    .venv/bin/python experiments/opt2912/trace_target.py --v3 1
"""
import argparse, os, time
import numpy as np
import mlx.core as mx
import mlx.optimizers as optim
import importlib
import rwkv_metal.model.rwkv7_x070 as X
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")
from rwkv_metal.pretrain.config import PretrainConfig
from rwkv_metal.pretrain.trainer import _make_step_simple
from rwkv_metal.model.x070_init import init_x070

p = argparse.ArgumentParser()
p.add_argument("--v3", type=int, default=1)
p.add_argument("--layers", type=int, default=12); p.add_argument("--dim", type=int, default=256)
p.add_argument("--vocab", type=int, default=16384); p.add_argument("--ctx", type=int, default=512)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--steps", type=int, default=20); p.add_argument("--wait", type=int, default=20)
p.add_argument("--only_wkv", type=int, default=0, help="1: крутить только WKV fwd+bwd формы шага (B, T, H=dim/64) -- счётчики без матмулов")
a = p.parse_args()
CK.V3 = bool(a.v3)
cfg = PretrainConfig(n_layer=a.layers, n_embd=a.dim, vocab_size=a.vocab, head_size=64, ctx_len=a.ctx,
                     batch_size=a.batch, resume=False, wandb=False)
mx.random.seed(0)
m = init_x070(X.RWKV7X070(cfg), seed=0); m.set_dtype("bfloat16")
opt = optim.AdamW(learning_rate=1e-4, betas=(cfg.beta1, cfg.beta2), eps=cfg.adam_eps)
step = _make_step_simple(m, opt, cfg)
xy = np.random.default_rng(0).integers(0, a.vocab, size=(a.batch, a.ctx + 1)).astype(np.int32)
x, y = mx.array(xy[:, :-1]), mx.array(xy[:, 1:])
if a.only_wkv:
    from rwkv_metal.kernel.wkv7 import wkv7
    H = a.dim // 64
    ks = mx.random.split(mx.random.key(1), 7)
    rnd = lambda i, s=1.0: (mx.random.normal((a.batch, a.ctx, H, 64), key=ks[i]) * s).astype(mx.bfloat16)
    r_, w_, k_, v_ = rnd(0), rnd(1), rnd(2, 0.3), rnd(3)
    kk = rnd(4); kk = (kk / mx.sqrt((kk.astype(mx.float32) ** 2).sum(-1, keepdims=True))).astype(mx.bfloat16)
    aa = mx.sigmoid(rnd(5)).astype(mx.bfloat16); cot = rnd(6).astype(mx.float32)
    def f(r, w, k, v, kk, aa):
        out, _ = wkv7(r, w, k, v, -kk, kk * aa, training=True, w_raw=True)
        return (out.astype(mx.float32) * cot).sum()
    g = mx.compile(mx.grad(f, argnums=tuple(range(6))))
    step = lambda x, y: (g(r_, w_, k_, v_, kk, aa), mx.array(0.0))
    a.steps = a.steps * 20                  # один вызов ~25 мс -- столько же секунд работы
l, n = step(x, y); mx.eval(l, n)          # компиляция до подключения
print(f"PID {os.getpid()}  ядро {'v3' if a.v3 else 'v2'}  -- подключайтесь, старт через {a.wait} с", flush=True)
time.sleep(a.wait)
for i in range(a.steps):
    t0 = time.perf_counter(); l, n = step(x, y); mx.eval(l, n)
    if i % 10 == 0:
        print(f"шаг {i}: {1000*(time.perf_counter()-t0):.0f} мс", flush=True)
print("готово", flush=True)
