"""Гейт PretrainConfig.loss_chunk_tokens: голова и лосс кусками (checkpoint на кусок)
дают тот же лосс и те же градиенты, что путь целиком.

fp32: |Δloss| < 1e-5, max|Δg| < 1e-3 при max|g| ~ 30 (меняется только порядок сложения);
с grad_checkpoint и без; размер куска не делит B*T (хвостовой кусок).
Отрицательный контроль: кусок, потерявший один токен целей, обязан дать другой лосс.

    python -m pytest -q tests/test_loss_chunk.py
"""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from rwkv_metal.pretrain.config import PretrainConfig
from rwkv_metal.model.rwkv7_x070 import RWKV7X070
from rwkv_metal.model.x070_init import init_x070


def _model():
    cfg = PretrainConfig(n_layer=2, n_embd=128, vocab_size=1000, head_size=64, resume=False)
    mx.random.seed(0)
    m = init_x070(RWKV7X070(cfg), seed=0)
    m.set_dtype("float32")
    return m


def _run(m, x, y, chunk, ckpt):
    m._loss_chunk, m._grad_ckpt = chunk, ckpt
    l, g = nn.value_and_grad(m, lambda a, b: m.loss(a, b).astype(mx.float32))(x, y)
    mx.eval(l, g)
    return l.item(), dict(tree_flatten(g))


def test_loss_chunk_matches_dense():
    m = _model()
    x = mx.random.randint(0, 1000, (2, 64))
    y = mx.random.randint(0, 1000, (2, 64))
    l0, g0 = _run(m, x, y, None, False)
    for chunk in (48, 128):
        for ckpt in (False, True):
            l, g = _run(m, x, y, chunk, ckpt)
            assert abs(l - l0) < 1e-5, (chunk, ckpt, l, l0)
            d = max(mx.abs(g[k] - g0[k]).max().item() for k in g0)
            assert d < 1e-3, (chunk, ckpt, d)
    # отрицательный контроль: другие цели -- другой лосс
    y2 = mx.concatenate([y[:, :-1], (y[:, -1:] + 1) % 1000], axis=1)
    l2, _ = _run(m, x, y2, 48, False)
    assert abs(l2 - l0) > 1e-6
