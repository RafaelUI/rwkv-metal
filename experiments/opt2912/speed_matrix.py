"""Скорость шага pretrain x070 по плечам, ЧЕРЕДУЯ плечи в одном процессе (устойчиво к нагреву:
безвентиляторный M4 троттлит, абсолютные мс плывут, отношения к base -- нет).

Плечи: base (как сейчас), v3 (ядро WKV v3), cast (выход WKV в bf16), new (оба).
Каждое плечо -- свой скомпилированный шаг; флаги читаются при трассировке, поэтому графы разные.
Модель и оптимизатор общие (на скорость значения весов не влияют).
Раунд: каждое плечо по --k шагов, порядок плеч сдвигается каждый раунд. Итог -- медиана мс на
плечо и медиана поражундного отношения к base. Печатает thermalState в начале и в конце.
"""
import argparse, json, statistics, subprocess, time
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
p.add_argument("--layers", type=int, default=12); p.add_argument("--dim", type=int, default=256)
p.add_argument("--vocab", type=int, default=16384); p.add_argument("--ctx", type=int, default=512)
p.add_argument("--batch", type=int, default=16); p.add_argument("--ckpt", type=int, default=0)
p.add_argument("--rounds", type=int, default=6); p.add_argument("--k", type=int, default=3)
p.add_argument("--arms", nargs="+", default=["base", "v3", "cast", "new"])
a = p.parse_args()
# (V3, CAST_WKV_OUTPUT, RESID_FP32, NATIVE_INPUTS, NATIVE_GRADS)
ARMS = {"base": (False, False, False, False, False), "v3": (True, False, False, False, False),
        "cast": (False, True, False, False, False), "new": (True, True, False, False, False),
        "hyb": (True, True, True, False, False), "v3n": (True, False, False, True, False),
        "newn": (True, True, False, True, False), "hybn": (True, True, True, True, False),
        "newg": (True, True, False, False, True), "hybg": (True, True, True, False, True)}
LNX_ARMS = {"hybl"}          # гибрид + LNX_FP32 (GroupNorm над fp32-выходом WKV)
ARMS["hybl"] = ARMS["hyb"]

def therm():
    try:
        return subprocess.run(["swift", "-e", "import Foundation; print(ProcessInfo.processInfo.thermalState.rawValue)"],
                              capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return "?"

th0 = therm()
cfg = PretrainConfig(n_layer=a.layers, n_embd=a.dim, vocab_size=a.vocab, head_size=64, ctx_len=a.ctx,
                     batch_size=a.batch, grad_checkpoint=bool(a.ckpt), resume=False, wandb=False)
mx.random.seed(0)
m = init_x070(X.RWKV7X070(cfg), seed=0); m._grad_ckpt = bool(a.ckpt); m.set_dtype("bfloat16")
opt = optim.AdamW(learning_rate=1e-4, betas=(cfg.beta1, cfg.beta2), eps=cfg.adam_eps)
rng = np.random.default_rng(0)
xy = rng.integers(0, a.vocab, size=(a.batch, a.ctx + 1)).astype(np.int32)
x, y = mx.array(xy[:, :-1]), mx.array(xy[:, 1:])

steps = {}
for arm in a.arms:
    v3, cast, resid, nat, ng = ARMS[arm]
    CK.V3, X.CAST_WKV_OUTPUT, X.RESID_FP32, CK.NATIVE_INPUTS, CK.NATIVE_GRADS = v3, cast, resid, nat, ng
    X.LNX_FP32 = arm in LNX_ARMS
    steps[arm] = _make_step_simple(m, opt, cfg)
    for _ in range(2):                       # трассировка + прогрев при флагах своего плеча
        l, n = steps[arm](x, y); mx.eval(l, n)
X.LNX_FP32 = False
CK.V3, X.CAST_WKV_OUTPUT, X.RESID_FP32, CK.NATIVE_INPUTS, CK.NATIVE_GRADS = False, False, False, False, False       # дальше флаги не читаются -- графы уже скомпилированы

times = {arm: [] for arm in a.arms}
ratios = {arm: [] for arm in a.arms}
for r in range(a.rounds):
    order = a.arms[r % len(a.arms):] + a.arms[:r % len(a.arms)]
    rt = {}
    for arm in order:
        ts = []
        for _ in range(a.k):
            t0 = time.perf_counter(); l, n = steps[arm](x, y); mx.eval(l, n)
            ts.append((time.perf_counter() - t0) * 1000)
        rt[arm] = statistics.median(ts); times[arm] += ts
    for arm in a.arms:
        ratios[arm].append(rt[arm] / rt["base"])
th1 = therm()
res = dict(L=a.layers, D=a.dim, V=a.vocab, T=a.ctx, B=a.batch, ckpt=a.ckpt, therm=f"{th0}->{th1}",
           ms={arm: round(statistics.median(times[arm]), 1) for arm in a.arms},
           ratio={arm: round(statistics.median(ratios[arm]), 3) for arm in a.arms},
           ratio_range={arm: [round(min(ratios[arm]), 3), round(max(ratios[arm]), 3)] for arm in a.arms})
print("SPEED " + json.dumps(res), flush=True)
