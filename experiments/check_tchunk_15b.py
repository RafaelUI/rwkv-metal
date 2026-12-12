"""Сверка градиентов кусков по T (sequential.value_and_grad_tchunk) с полным путём на 1.5B .rwkvq (LoRA верхней половины, bf16-адаптеры, T1024, docs/*.md)."""
import glob, os, numpy as np, mlx.core as mx, rwkv_metal as rk
from mlx.utils import tree_flatten
from rwkv_metal.lora import sequential as seq
m, cfg, info = rk.lora.load_rwkvq_model(os.path.expanduser("~/Develop/tests/rwkv7-g1l-1.5b-ctx34304.rwkvq"), rank=16, alpha=32.0, layers=range(12,24), verbose=False)
mx.set_cache_limit(int(1.5e9))
ids = rk.WorldTokenizer().encode("\n\n".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob("docs/*.md"))))
T=1024; x=mx.array(ids[:T])[None]; y=mx.array(ids[1:T+1])[None]
# LoRA B -- не ноль, иначе градиент по A тождественно 0
from mlx.utils import tree_map
mx.random.seed(0)
m.update(tree_map(lambda p: p + 0.01*mx.random.normal(p.shape).astype(p.dtype), m.trainable_parameters()))
def run(fn):
    l,g=fn(); mx.eval(l,g); return l.item(), {k:v.astype(mx.float32) for k,v in tree_flatten(g)}
l0,g0=run(lambda: seq.value_and_grad(m,x,y,256))
l0b,g0b=run(lambda: seq.value_and_grad(m,x,y,256))
l1,g1=run(lambda: seq.value_and_grad_tchunk(m,x,y,1024,256))
l2,g2=run(lambda: seq.value_and_grad_tchunk(m,x,y,512,256))
l3,g3=run(lambda: seq.value_and_grad_tchunk(m,x,y,128,256))
lc,gc=run(lambda: seq.value_and_grad_tchunk(m,x,y,512,256,carry=False))
def rel(g):
    r=[(mx.abs(g[k]-g0[k]).max()/(mx.abs(g0[k]).max()+1e-30)).item() for k in g0]
    return f"худший {max(r):.1e}, медиана {np.median(r):.1e}"
print("loss", l0, l0b, l1, l2, l3, "без передачи", lc)
print("повтор полного", rel(g0b)); print("один кусок 1024", rel(g1)); print("кусок 512", rel(g2)); print("кусок 128", rel(g3)); print("без передачи 512", rel(gc))
print("dtype LoRA:", {v.dtype for _,v in tree_flatten(m.trainable_parameters())})
lh,gh=run(lambda: seq.value_and_grad(m,x,y,128))
print("пол: полный путь, кусок головы 128 против 256:", rel(gh))
