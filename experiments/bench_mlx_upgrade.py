"""Замер шага pretrain: MLX 0.31.2 vs 0.32.5, grad checkpoint, синхронный/конвейерный цикл.

Память смотреть снаружи: /usr/bin/time -l python experiments/bench_mlx_upgrade.py ...
(peak memory footprint). Данные синтетические, словарь 16k.
"""
import argparse, time
import numpy as np
import mlx.core as mx
import mlx.optimizers as optim

from rwkv_metal.pretrain.config import PretrainConfig
from rwkv_metal.pretrain.trainer import _make_step_simple
from rwkv_metal.model.rwkv7_x070 import RWKV7X070
from rwkv_metal.model.x070_init import init_x070

p = argparse.ArgumentParser()
p.add_argument("--layers", type=int, default=12)
p.add_argument("--dim", type=int, default=256)
p.add_argument("--vocab", type=int, default=16384)
p.add_argument("--ctx", type=int, default=512)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--ckpt", type=int, default=0)
p.add_argument("--mode", choices=["sync", "async"], default="sync")
p.add_argument("--math_mode", default="", help="safe|relaxed|fast для mx.fast.metal_kernel (только 0.32+)")
p.add_argument("--w_fp32", type=int, default=-1, help="-1 -- не трогать (окружение RWKV_W_FP32)")
p.add_argument("--w_in_kernel", type=int, default=-1, help="rwkv7_x070.W_IN_KERNEL; -1 -- окружение")
p.add_argument("--native", type=int, default=-1, help="wkv7_checkpoint.NATIVE_INPUTS; -1 -- окружение")
p.add_argument("--cache_gb", type=float, default=-1)
p.add_argument("--loss_chunk", type=int, default=0)
p.add_argument("--steps", type=int, default=30)
p.add_argument("--warmup", type=int, default=3)
a = p.parse_args()
if a.math_mode:
    _orig_mk = mx.fast.metal_kernel
    def _mk(*args, **kw):
        kw["name"] = kw["name"] + "_" + a.math_mode
        kw["compile_options"] = {"math_mode": a.math_mode}
        return _orig_mk(*args, **kw)
    mx.fast.metal_kernel = _mk
if a.cache_gb >= 0:
    mx.set_cache_limit(int(a.cache_gb * 2**30))

cfg = PretrainConfig(n_layer=a.layers, n_embd=a.dim, vocab_size=a.vocab, head_size=64,
                     ctx_len=a.ctx, batch_size=a.batch, grad_checkpoint=bool(a.ckpt),
                     resume=False, wandb=False)
mx.random.seed(0)
import rwkv_metal.model.rwkv7_x070 as _X
import importlib; _CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")
# -1 -- не трогать: флаг берётся из окружения (RWKV_W_FP32, RWKV_W_IN_KERNEL, WKV_NATIVE_INPUTS)
if a.w_fp32 >= 0: _X.W_FP32 = bool(a.w_fp32)
if a.w_in_kernel >= 0: _X.W_IN_KERNEL = bool(a.w_in_kernel)
if a.native >= 0: _CK.NATIVE_INPUTS = bool(a.native)
model = RWKV7X070(cfg)
model._grad_ckpt = cfg.grad_checkpoint
model._loss_chunk = a.loss_chunk or None
model = init_x070(model, seed=0)
model.set_dtype(cfg.dtype)
opt = optim.AdamW(learning_rate=1e-3, betas=(cfg.beta1, cfg.beta2), eps=cfg.adam_eps,
                  weight_decay=cfg.weight_decay)
step = _make_step_simple(model, opt, cfg)

rng = np.random.default_rng(0)
data = rng.integers(0, a.vocab, size=(4 * a.batch, a.ctx + 1), dtype=np.uint16)

def batch(i):
    # имитирует train_ds.batch: срез uint16 -> int32 mx.array
    rows = data[(i * a.batch) % (3 * a.batch):][:a.batch].astype(np.int32)
    return mx.array(rows[:, :-1]), mx.array(rows[:, 1:])

def run(n, start):
    losses = []
    if a.mode == "sync":
        for i in range(start, start + n):
            x, y = batch(i)
            loss, norm = step(x, y)
            mx.eval(loss, norm)
            losses.append(loss.item())
    else:
        x, y = batch(start)
        loss, norm = step(x, y)
        mx.async_eval(loss, norm)
        for i in range(start + 1, start + n):
            x, y = batch(i)
            nloss, nnorm = step(x, y)
            mx.async_eval(nloss, nnorm)
            losses.append(loss.item())
            loss, norm = nloss, nnorm
        losses.append(loss.item())
    return losses

run(a.warmup, 0)
t0 = time.perf_counter()
losses = run(a.steps, a.warmup)
dt = time.perf_counter() - t0
tok = a.steps * a.batch * a.ctx
print(f"RESULT mlx={mx.__version__} L={a.layers} D={a.dim} T={a.ctx} B={a.batch} ckpt={a.ckpt} "
      f"mode={a.mode} lchunk={a.loss_chunk} cache_gb={a.cache_gb} math={a.math_mode or "default"} w_fp32={int(_X.W_FP32)} w_in_kernel={int(_X.W_IN_KERNEL)} native={int(_CK.NATIVE_INPUTS)} step_ms={1000*dt/a.steps:.1f} tok_s={tok/dt:.0f} "
      f"loss_first={losses[0]:.4f} loss_last={losses[-1]:.4f}")
