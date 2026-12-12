"""Гейт: обратный проход по блокам кусками по T с передачей состояния
(lora/sequential.value_and_grad_tchunk) = тот же путь целиком (value_and_grad).

LoRA на всех слоях и на верхнем слое, кусок кратный 16 и нет (хвост), с весами
лосса, state-tuning (state0: градиент по начальному состоянию), прежний путь без W_IN_KERNEL; fp32.
Отрицательный контроль: куски без передачи состояния (carry=False) -- другие
лосс и градиенты.

    python -m pytest -q tests/test_tchunk.py
"""
import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

import rwkv_metal as rk
import rwkv_metal.model.rwkv7_x070 as X
from rwkv_metal.lora import sequential as seq
from rwkv_metal.pretrain.config import PretrainConfig
from rwkv_metal.model.x070_init import init_x070

V, T = 300, 96
# Допуск градиентов -- по замеренному полу (fp32, этот гейт): тот же путь целиком, но
# батч 2 как два батча по 1 -- 2.4e-4 (порядок сложения в матмулах градиента весов);
# куски 16/32/48/64/80 -- худший параметр 5.1e-4/6.3e-4/2.4e-4/2.4e-4/1.9e-5 (всегда
# r_proj.lora_b верхнего слоя, сильное взаимное сокращение), медиана по параметрам
# ~1e-5, один кусок на всю длину -- побитно 0; лосс -- побитно. Ошибка не растёт с
# числом кусков. Без передачи состояния -- > 1e-2.
GTOL = 2e-3


def _model(lora_layers=None, seed=0):
    cfg = PretrainConfig(n_layer=3, n_embd=128, vocab_size=V, head_size=64, resume=False)
    mx.random.seed(seed)
    m = init_x070(X.RWKV7X070(cfg), seed=seed)
    m.update(tree_map(lambda p: p + 0.05 * mx.random.normal(p.shape), m.parameters()))
    m.set_dtype("float32")
    if lora_layers != "state":
        m, _ = rk.add_lora(m, rank=4, alpha=8.0, layers=lora_layers)
    else:
        from rwkv_metal.model.initial_state import prepare_state_tuning
        prepare_state_tuning(m, train=("wkv", "tmix_shift", "cmix_shift"))
    m.update(tree_map(lambda p: p + 0.02 * mx.random.normal(p.shape), m.trainable_parameters()))
    return m


def _data(seed=1):
    mx.random.seed(seed)
    x = mx.random.randint(0, V, (2, T)); y = mx.random.randint(0, V, (2, T))
    w = (mx.random.uniform(shape=(2, T)) > 0.3).astype(mx.float32)
    return x, y, w


def _rel(a, b):
    return (mx.abs(a - b).max() / (mx.abs(b).max() + 1e-30)).item()


def _cmp(m, chunk, weights=None, carry=True):
    x, y, w = _data()
    w = w if weights else None
    l0, g0 = seq.value_and_grad(m, x, y, 40, weights=w)
    l1, g1 = seq.value_and_grad_tchunk(m, x, y, chunk, 40, weights=w, carry=carry)
    mx.eval(l0, g0, l1, g1)
    g0, g1 = dict(tree_flatten(g0)), dict(tree_flatten(g1))
    assert g0.keys() == g1.keys(), (set(g0) ^ set(g1))
    return abs(l1.item() - l0.item()), max(_rel(g1[k], g0[k]) for k in g0)


def test_tchunk_lora_all_layers():
    m = _model()
    for chunk in (32, 48, 40):
        dl, dg = _cmp(m, chunk)
        assert dl < 1e-6 and dg < GTOL, (chunk, dl, dg)


def test_tchunk_lora_top_layer_with_weights():
    m = _model(lora_layers=[2])
    dl, dg = _cmp(m, 32, weights=True)
    assert dl < 1e-6 and dg < GTOL, (dl, dg)


def test_tchunk_state_tuning():
    m = _model(lora_layers="state")
    dl, dg = _cmp(m, 32)
    assert dl < 1e-6 and dg < GTOL, (dl, dg)


def test_tchunk_rounded_w():
    m = _model()
    saved_wk = X.W_IN_KERNEL
    X.W_IN_KERNEL = False     # прежний путь (w округляется к типу модели)
    try:
        dl, dg = _cmp(m, 32)
    finally:
        X.W_IN_KERNEL = saved_wk
    assert dl < 1e-6 and dg < GTOL, (dl, dg)


def test_tchunk_negative_control_no_carry():
    m = _model()
    dl, dg = _cmp(m, 32, carry=False)
    assert dl > 1e-4 and dg > 1e-2, (dl, dg)
