"""Шаг pretrain x070 с флагами оптимизаций (A/B). Память -- снаружи: /usr/bin/time -l.

--cast_dense: rwkv7_x070.CAST_DENSE_INPUT (матмул в типе веса, поток fp32)
--cast_wkv:   rwkv7_x070.CAST_WKV_OUTPUT (выход WKV -> тип модели, весь поток bf16)
--native:     wkv7_checkpoint.NATIVE_INPUTS
Печатает строку RESULT с медианой мс/шаг и лоссами.
"""
import argparse, time, statistics, json
import numpy as np
import mlx.core as mx
import mlx.optimizers as optim

from rwkv_metal.pretrain.config import PretrainConfig
from rwkv_metal.pretrain.trainer import _make_step_simple
from rwkv_metal.model.rwkv7_x070 import RWKV7X070
from rwkv_metal.model.x070_init import init_x070
import rwkv_metal.model.rwkv7_x070 as X
import importlib
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")

p = argparse.ArgumentParser()
p.add_argument("--layers", type=int, default=12)
p.add_argument("--dim", type=int, default=256)
p.add_argument("--vocab", type=int, default=16384)
p.add_argument("--ctx", type=int, default=512)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--ckpt", type=int, default=0)
p.add_argument("--cast_dense", type=int, default=0)
p.add_argument("--cast_wkv", type=int, default=0)
p.add_argument("--native", type=int, default=0)
p.add_argument("--dtype", default="bfloat16")
p.add_argument("--steps", type=int, default=20)
p.add_argument("--warmup", type=int, default=3)
p.add_argument("--tag", default="")
p.add_argument("--bwd3", type=int, default=0)
p.add_argument("--resid", type=int, default=0)
a = p.parse_args()

X.CAST_DENSE_INPUT = bool(a.cast_dense)
X.CAST_WKV_OUTPUT = bool(a.cast_wkv)
CK.NATIVE_INPUTS = bool(a.native)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CK.V3 = bool(a.bwd3)
X.RESID_FP32 = bool(a.resid)   # ядро v3 из пакета (wkv7_checkpoint.V3)

cfg = PretrainConfig(n_layer=a.layers, n_embd=a.dim, vocab_size=a.vocab, head_size=64,
                     ctx_len=a.ctx, batch_size=a.batch, grad_checkpoint=bool(a.ckpt),
                     dtype=a.dtype, resume=False, wandb=False)
mx.random.seed(0)
model = RWKV7X070(cfg)
model._grad_ckpt = cfg.grad_checkpoint
model = init_x070(model, seed=0)
model.set_dtype(cfg.dtype)
opt = optim.AdamW(learning_rate=1e-3, betas=(cfg.beta1, cfg.beta2), eps=cfg.adam_eps,
                  weight_decay=cfg.weight_decay)
step = _make_step_simple(model, opt, cfg)

rng = np.random.default_rng(0)
data = rng.integers(0, a.vocab, size=(4 * a.batch, a.ctx + 1), dtype=np.uint16)
def batch(i):
    rows = data[(i * a.batch) % (3 * a.batch):][:a.batch].astype(np.int32)
    return mx.array(rows[:, :-1]), mx.array(rows[:, 1:])

losses, ts = [], []
for i in range(a.warmup + a.steps):
    x, y = batch(i)
    t0 = time.perf_counter()
    loss, norm = step(x, y)
    mx.eval(loss, norm)
    dt = time.perf_counter() - t0
    if i >= a.warmup:
        ts.append(dt * 1000)
    losses.append(loss.item())
ms = statistics.median(ts)
tok = a.batch * a.ctx
print("RESULT " + json.dumps(dict(tag=a.tag, L=a.layers, D=a.dim, T=a.ctx, B=a.batch, ckpt=a.ckpt,
      cast_dense=a.cast_dense, cast_wkv=a.cast_wkv, native=a.native, bwd3=a.bwd3, resid=a.resid, dtype=a.dtype,
      step_ms=round(ms, 1), tok_s=round(tok / ms * 1000), loss_first=round(losses[0], 5),
      loss_last=round(losses[-1], 5), peak_active_MB=round(mx.get_peak_memory() / 2**20))))
