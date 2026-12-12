"""Влияние округления затухания w к типу модели (bf16/fp16) перед ядром WKV.

Сравнивает логиты модели при rwkv7_x070.W_FP32 = False (как сейчас) и True с эталоном
(для .pth -- та же модель в fp32; для .rwkvq -- param_dtype fp32). Текст -- docs/*.md.
Печатает KL(эталон || вариант) средний по позициям, лосс, и долю w, которые в типе
модели округляются ровно в 1.0.
"""
import argparse, glob, os
import mlx.core as mx
import rwkv_metal as rk
from rwkv_metal.model import rwkv7_x070 as X

p = argparse.ArgumentParser()
p.add_argument("--path", required=True)
p.add_argument("--dtype", default="bfloat16")
p.add_argument("--T", type=int, default=2048)
a = p.parse_args(); a.path = os.path.expanduser(a.path)
ids = rk.WorldTokenizer().encode("\n\n".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob("docs/*.md"))))
x = mx.array(ids[:a.T])[None]; y = mx.array(ids[1:a.T + 1])[None]

def load(dt):
    if a.path.endswith(".rwkvq"):
        m, cfg, _ = rk.lora.load_rwkvq_model(a.path, rank=0, verbose=False, param_dtype=dt)
    else:
        m, cfg = rk.load_pretrained(a.path); m.set_dtype(dt)
    return m

# доля w, округляемых в 1.0: перехват exp в формуле затухания
hits = []
orig_exp = mx.exp
def spy_exp(z):
    out = orig_exp(z)
    if out.dtype == mx.float32 and out.ndim == 3:
        hits.append(out)
    return out

def logp(m, capture=False):
    if capture: mx.exp = spy_exp
    try:
        lg = m(x).astype(mx.float32)[0]
    finally:
        mx.exp = orig_exp
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    mx.eval(lp); return lp

ref_dt = "float32" if not a.path.endswith(".rwkvq") else "fp32"
X.W_IN_KERNEL = False   # сравнение -- через W_FP32, он действует только без W_IN_KERNEL
X.W_FP32 = True
ref = logp(load(ref_dt))
m = load(a.dtype if not a.path.endswith(".rwkvq") else "fp16")
mdt = next(v.dtype for k, v in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(m.parameters()) if k.endswith("ln0.weight"))
res = {}
for flag in (False, True):
    X.W_FP32 = flag; hits.clear()
    lp = logp(m, capture=not flag)
    kl = (mx.exp(ref) * (ref - lp)).sum(-1).mean().item()
    loss = -mx.take_along_axis(lp, y[0][:, None], axis=-1).mean().item()
    res[flag] = (kl, loss)
    if not flag and hits:
        ws = mx.concatenate([h.reshape(-1) for h in hits])
        rounded = ws.astype(mdt).astype(mx.float32)
        frac1 = (rounded == 1.0).mean().item()
        slow = (ws > 0.999).mean().item()
        relerr = (mx.abs((1 - rounded) - (1 - ws)) / (1 - ws + 1e-12))
        print(f"  w: доля > 0.999 = {slow:.4f}; в {mdt} округляется в 1.0: {frac1:.4f}; "
              f"медиана отн. ошибки (1-w): {mx.sort(relerr)[relerr.size//2].item():.2e}")
ref_loss = -mx.take_along_axis(ref, y[0][:, None], axis=-1).mean().item()
print(f"RESULT {os.path.basename(a.path)} model={mdt} T={a.T} ref_loss={ref_loss:.4f} | "
      f"w_rounded: KL={res[False][0]:.3e} loss={res[False][1]:.4f} | "
      f"w_fp32: KL={res[True][0]:.3e} loss={res[True][1]:.4f}")
