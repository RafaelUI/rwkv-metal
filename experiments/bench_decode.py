"""Декод по одному токену и префилл на World 0.1B: время шага, для сравнения версий MLX."""
import os, time, argparse
import mlx.core as mx
import rwkv_metal as rk
p = argparse.ArgumentParser(); p.add_argument("--B", type=int, default=1); p.add_argument("--steps", type=int, default=200)
a = p.parse_args()
path = os.path.expanduser("~/Develop/SwiftRWKV/.testdata/RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth")
model, cfg = rk.load_pretrained(path); model.set_dtype("bfloat16")
mx.random.seed(0)
ids = mx.random.randint(0, 65536, (a.B, 1024))
for _ in range(2):
    h, st = model.body(ids, return_state=True); mx.eval(h, st.wkv if hasattr(st, "wkv") else h)
t0 = time.perf_counter()
for _ in range(3):
    h, st = model.body(ids, return_state=True); lg = model.head(h[:, -1]); mx.eval(lg)
pre = (time.perf_counter() - t0) / 3
tok = mx.argmax(lg, axis=-1)[:, None]
def step(tok, st):
    h, st = model.body(tok, state=st, return_state=True)
    return mx.argmax(model.head(h[:, -1]), axis=-1)[:, None], st
for _ in range(10):
    tok, st = step(tok, st); mx.eval(tok)
t0 = time.perf_counter()
for _ in range(a.steps):
    tok, st = step(tok, st); mx.eval(tok)
dec = (time.perf_counter() - t0) / a.steps
print(f"RESULT mlx={mx.__version__} B={a.B} prefill1024_ms={1000*pre:.1f} decode_ms={1000*dec:.2f}")
