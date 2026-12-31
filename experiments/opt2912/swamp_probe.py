"""Поглощение вклада ветви в bf16-потоке: при x + h в bf16 малая добавка h теряется.
Для каждого слоя (fp32-проход на сохранённой точке): |h| / |x| (медиана по элементам), доля элементов,
где bf16(x + h) == bf16(x) при h != 0 (вклад потерян целиком), и относительная потеря вклада
||bf16(x_b + h) - (x_b + h)|| / ||h||."""
import numpy as np, mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
import rwkv_metal.model.rwkv7_x070 as X
from rwkv_metal.pretrain.config import PretrainConfig
L, D, V, T, B = 24, 256, 16384, 512, 8
cfg = PretrainConfig(n_layer=L, n_embd=D, vocab_size=V, head_size=64, ctx_len=T, batch_size=B, resume=False, wandb=False)
m = X.RWKV7X070(cfg); m.set_dtype("bfloat16"); m.load_weights(f"/tmp/opt2912/point_{L}x{D}_v{V}_w300.safetensors")
ref = X.RWKV7X070(cfg); ref.update(tree_unflatten([(k, v.astype(mx.float32)) for k, v in tree_flatten(m.parameters())]))
VA = np.load("/tmp/opt2912/ruslit16k.npz")["val"].astype(np.int32)
off = np.random.default_rng(3).integers(0, len(VA) - T - 1, size=B)
idx = mx.array(np.stack([VA[o:o + T] for o in off]))
bf = mx.bfloat16
def meas(x, h):
    xb = x.astype(bf)
    s = (xb + h.astype(bf))                           # сумма в bf16, как в чистом bf16-потоке
    lost_all = mx.logical_and(s == xb, h.astype(bf) != 0)
    loss = mx.linalg.norm((s.astype(mx.float32) - (xb.astype(mx.float32) + h)).reshape(-1)) / mx.linalg.norm(h.reshape(-1))
    ratio = mx.abs(h) / (mx.abs(x) + 1e-30)
    return float(np.median(np.array(ratio.reshape(-1)[::97]))), float(lost_all.mean()), float(loss)
x = ref.ln0(ref.emb(idx)); v_first = None
print(" слой | tmix: |h|/|x| мед, потеряно целиком, потеря вклада | cmix: то же | |x| rms")
for i, blk in enumerate(ref.blocks):
    h, v_first = blk.tmix(blk.ln1(x), v_first)
    a = meas(x, h); x = x + h
    c = blk.cmix(blk.ln2(x))
    b = meas(x, c); x = x + c
    if i % 3 == 0 or i == L - 1:
        print(f" {i:4d} | {a[0]:.4f} {a[1]*100:5.1f}% {a[2]*100:5.1f}% | {b[0]:.4f} {b[1]*100:5.1f}% {b[2]*100:5.1f}% | {float(mx.sqrt((x*x).mean())):.2f}")
