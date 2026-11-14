"""
rwkv_metal.model.x070_init
==========================
Инициализация RWKV-7 x070 «с нуля» -- для предобучения `RWKV7X070`.

Порт официальной инициализации BlinkDL/RWKV-LM (RWKV-v7/train_temp/src/model.py:
RWKV_Tmix_x070.__init__, RWKV_CMix_x070.__init__, RWKV.generate_init_weight) -- через
SwiftRWKV `Sources/RWKVGen/Training/X070Init.swift`, с которым совпадает ПОБИТНО
(тот же генератор MLX, тот же порядок случайных вызовов, тот же счёт кривых; гейт
tests/test_x070_init.py сверяет sha256 каждого тензора с дампом Swift).

Зачем. `init_weights` (model/rwkv7.py) инициализирует упрощённую модель `RWKV7`: у
неё нет w0 (поканального смещения затухания), и на старте у всех каналов одно затухание
exp(-0.6065*sigmoid(0)) = 0.738 -- разброс горизонтов памяти модель может получить
только через LoRA от входа. Здесь w0 -- официальная кривая: каналы от быстрого
забывания до долгой памяти, с глубиной -- к более долгой.

Что задаётся (C -- ширина, N -- размер головы, L -- число слоёв, l -- номер слоя):
  emb ~ U(-1e-4, 1e-4); ln* = (1, 0); head -- ортогональная, gain 0.5*sqrt(V/C) при V > C;
  x_r/w/k/v/a/g = 1 - (i/C)^(k*(1 - l/L)), k = 0.2/0.9/0.7/0.7/0.9/0.2; cmix.x_k -- k = (1 - l/L)^4;
  w0 = -6 + 6*(n/(C-1))^(1 + (l/(L-1))^0.3) + 0.5 + 2.5*zigzag; a0 = -0.19 + 0.3*zigzag + 0.4*linear;
  v0 = 0.73 - 0.4*linear; LoRA: A = 0, B -- ортогональная *0.1;
  k_k = 0.71 - 0.1*linear, k_a = 1.02, r_k = -0.04;
  r/v_proj ~ U(+-0.5/sqrt(C)), k_proj -- в 10 раз уже, o_proj = 0; ln_x.weight = ((l+1)/L)^0.7;
  cmix.key ~ U(+-0.5/sqrt(C)), cmix.value = 0.

Ранги -- `lora_ranks` (формула rwkv-metal, она же умолчание Swift), ширина cmix -- 4C.
"""

import math

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


def _orthogonal(shape, gain):
    """nn.init.orthogonal_: Q из QR гауссовой матрицы, знаки по диагонали R; gain как есть.

    Тот же порядок операций, что X070Init.orthogonal в SwiftRWKV (побитное совпадение)."""
    rows, cols = shape
    flip = rows < cols
    m, n = (cols, rows) if flip else (rows, cols)
    a = mx.random.normal((m, n))
    q, r = mx.linalg.qr(a, stream=mx.cpu)
    d = mx.diag(r)
    signs = mx.where(d < 0, mx.array(-1.0, mx.float32), mx.array(1.0, mx.float32))
    out = q * signs.reshape(1, n)
    if flip:
        out = out.T
    res = out * gain
    mx.eval(res)
    return res


def _ortho_init(shape, scale):
    """ortho_init из RWKV_Tmix_x070: при rows > cols масштаб домножается на sqrt(rows/cols)."""
    rows, cols = shape
    gain = math.sqrt(rows / cols) if rows > cols else 1.0
    return _orthogonal(shape, float(gain * scale))


def _f32(xs):
    return mx.array([float(x) for x in xs], dtype=mx.float32)


def _lerp_curve(C, k):
    return _f32([1.0 - (i / C) ** k for i in range(C)])


def x070_init_weights(n_layer, n_embd, vocab_size, head_size=64, seed=0, ranks=None):
    """Словарь весов x070 в именах `RWKV7X070` (формы как у его параметров), fp32."""
    from .rwkv7_x070 import lora_ranks
    mx.random.seed(seed)
    C, N, V, L = n_embd, head_size, vocab_size, n_layer
    H = C // N
    r = ranks or lora_ranks(C)
    ffn = int(math.floor(C * 4.0 / 32)) * 32

    w = {}
    w["emb.weight"] = mx.random.uniform(low=-1e-4, high=1e-4, shape=(V, C))
    w["ln0.weight"] = mx.ones((C,))
    w["ln0.bias"] = mx.zeros((C,))
    w["ln_out.weight"] = mx.ones((C,))
    w["ln_out.bias"] = mx.zeros((C,))
    head_gain = 0.5 * math.sqrt(V / C) if V > C else 0.5
    w["head.weight"] = _orthogonal((V, C), _f32([head_gain])[0].item())

    # кривые по каналам -- арифметикой fp32, как в Swift (Float): каждая операция
    # округляется до fp32 (_fl); счёт в double с одним округлением после +,-,*,/
    # даёт ровно результат fp32-операции (53 >= 2*24 + 2 бит)
    linear = mx.array([_fl(_fl(_fl(n) / _fl(C - 1)) - 0.5) for n in range(C)], dtype=mx.float32)
    half = _fl(_fl(N - 1) / 2)
    zz = []
    for n in range(C):
        z = _fl(_fl(_fl(n % N) - half) / half)
        zz.append(_fl(z * abs(z)))
    zigzag = mx.array(zz, dtype=mx.float32)

    for layer in range(L):
        p = f"blocks.{layer}."
        tp, cp = p + "tmix.", p + "cmix."
        ratio01 = layer / (L - 1) if L > 1 else 0.0
        ratio1a = 1.0 - layer / L

        w[p + "ln1.weight"] = mx.ones((C,))
        w[p + "ln1.bias"] = mx.zeros((C,))
        w[p + "ln2.weight"] = mx.ones((C,))
        w[p + "ln2.bias"] = mx.zeros((C,))

        for name, k in (("x_r", 0.2), ("x_w", 0.9), ("x_k", 0.7), ("x_v", 0.7), ("x_a", 0.9), ("x_g", 0.2)):
            w[tp + name] = _lerp_curve(C, k * ratio1a).reshape(1, 1, C)

        expo = 1.0 + ratio01 ** 0.3
        www = _f32([-6.0 + 6.0 * (n / (C - 1)) ** expo for n in range(C)])
        w[tp + "w_lora_B.bias"] = www + 0.5 + zigzag * 2.5
        w[tp + "a_lora_B.bias"] = mx.array(-0.19, mx.float32) + zigzag * 0.3 + linear * 0.4
        if layer > 0:
            w[tp + "v_lora_B.bias"] = mx.array(0.73, mx.float32) - linear * 0.4

        for name, rank in (("w", r["w"]), ("a", r["a"]), ("g", r["g"])):
            w[tp + f"{name}_lora_A.weight"] = mx.zeros((rank, C))
            w[tp + f"{name}_lora_B.weight"] = _ortho_init((rank, C), 0.1).T
        if layer > 0:
            w[tp + "v_lora_A.weight"] = mx.zeros((r["v"], C))
            w[tp + "v_lora_B.weight"] = _ortho_init((r["v"], C), 0.1).T

        w[tp + "k_k"] = (mx.array(0.71, mx.float32) - linear * 0.1).reshape(H, N)
        w[tp + "k_a"] = mx.full((H, N), 1.02, dtype=mx.float32)
        w[tp + "r_k"] = mx.full((H, N), -0.04, dtype=mx.float32)

        s = _fl(0.5 / math.sqrt(C))
        w[tp + "r_proj.weight"] = mx.random.uniform(low=-s, high=s, shape=(C, C))
        w[tp + "k_proj.weight"] = mx.random.uniform(low=-s * _fl(0.1), high=s * _fl(0.1), shape=(C, C))
        w[tp + "v_proj.weight"] = mx.random.uniform(low=-s, high=s, shape=(C, C))
        w[tp + "o_proj.weight"] = mx.zeros((C, C))

        w[tp + "ln_x.weight"] = mx.full((C,), _fl(((layer + 1) / L) ** 0.7), dtype=mx.float32)
        w[tp + "ln_x.bias"] = mx.zeros((C,))

        w[cp + "x_k"] = _lerp_curve(C, ratio1a ** 4).reshape(1, 1, C)
        w[cp + "key.weight"] = mx.random.uniform(low=-s, high=s, shape=(ffn, C))
        w[cp + "value.weight"] = mx.zeros((C, ffn))

    mx.eval(list(w.values()))
    return w


def _fl(x):
    """float -> fp32 -> float: арифметика Float из Swift."""
    import struct
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def init_x070(model, seed: int = 0):
    """Инициализировать `RWKV7X070` с нуля (на месте); возвращает модель.

    Все параметры модели заданы; лишних и недостающих ключей нет -- иначе отказ."""
    from .rwkv7_x070 import RWKV7X070
    if not isinstance(model, RWKV7X070):
        raise TypeError(f"init_x070 инициализирует RWKV7X070, а не {type(model).__name__} "
                        f"(упрощённой RWKV7 -- init_weights)")
    cfg = model.config
    w = x070_init_weights(cfg.n_layer, cfg.n_embd, cfg.vocab_size, cfg.head_size, seed=seed,
                          ranks=model.ranks)
    have = dict(tree_flatten(model.parameters()))
    missing, extra = sorted(set(have) - set(w)), sorted(set(w) - set(have))
    if missing or extra:
        raise ValueError(f"init_x070: ключи не сходятся с моделью: нет {missing[:5]}, лишние {extra[:5]}")
    for k, v in w.items():
        if tuple(have[k].shape) != tuple(v.shape):
            raise ValueError(f"init_x070: {k}: форма {tuple(v.shape)}, у модели {tuple(have[k].shape)}")
    model.update(tree_unflatten(list(w.items())))
    mx.eval(model.parameters())
    return model
