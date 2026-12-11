"""Доля нулей после ReLU² в FFN (cmix) -- стоит ли разреженный down-проход на декоде.

relu(key(x))² = 0 ровно там, где key(x) <= 0; строки value для таких каналов
можно не читать. Декод упирается в чтение весов: выигрыш -- примерно доля нулей
от чтения value (половина FFN). Печатает по слоям среднюю долю нулей на токен,
5-й перцентиль по токенам (худший случай для фиксированного бюджета) и долю каналов,
нулевых у ВСЕХ токенов окна (мёртвые). Текст -- --data (иначе docs/*.md).

    python experiments/probe_ffn_sparsity.py --path ~/.../model.pth [--rwkvq]
"""
import argparse, glob, os
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import rwkv_metal as rk
from rwkv_metal.model import rwkv7_x070 as X

p = argparse.ArgumentParser()
p.add_argument("--path", required=True)
p.add_argument("--data", default="")
p.add_argument("--T", type=int, default=1024)
p.add_argument("--windows", type=int, default=4)
a = p.parse_args(); a.path = os.path.expanduser(a.path)
text = open(os.path.expanduser(a.data), encoding="utf-8").read() if a.data else \
    "\n\n".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob("docs/*.md")))
ids = rk.WorldTokenizer().encode(text)
if a.path.endswith(".rwkvq"):
    m, cfg, _ = rk.lora.load_rwkvq_model(a.path, rank=0, verbose=False)
else:
    m, cfg = rk.load_pretrained(a.path); m.set_dtype(mx.bfloat16)

stats = {}
orig = X.RWKV_CMix_x070.__call__


def spy(self, x, x_prev=None, doc_start=None):
    xx = X._token_shift(x, x_prev, doc_start) - x
    k = nn.relu(X.dense(self.key, x + xx * self.x_k))
    z = (k == 0)
    stats.setdefault(id(self), []).append((z.mean(axis=-1).reshape(-1), z.all(axis=(0, 1))))
    return X.dense(self.value, k ** 2)


X.RWKV_CMix_x070.__call__ = spy
order = [id(b.cmix) for b in m.blocks]
for wi in range(a.windows):
    x = mx.array(ids[wi * a.T:(wi + 1) * a.T])[None]
    mx.eval(m(x))
rows = []
for l, key in enumerate(order):
    per_tok = np.concatenate([np.array(s[0]) for s in stats[key]])
    dead = np.array(mx.stack([s[1] for s in stats[key]]).all(axis=0)).mean()
    rows.append((per_tok.mean(), np.percentile(per_tok, 5), dead))
    print(f"слой {l:2d}: нулей {per_tok.mean():.3f} (p5 {np.percentile(per_tok, 5):.3f}), мёртвых каналов {dead:.3f}")
r = np.array(rows)
print(f"RESULT {os.path.basename(a.path)} T={a.T}x{a.windows} нулей в среднем {r[:,0].mean():.3f} "
      f"(мин по слоям {r[:,0].min():.3f}, макс {r[:,0].max():.3f}), p5 средний {r[:,1].mean():.3f}, "
      f"мёртвых {r[:,2].mean():.4f}")
