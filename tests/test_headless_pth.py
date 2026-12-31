"""Гейт (01.01): .pth без головы ЯМ (векторная модель) грузится load_pretrained.

Файл собирается из настоящего World 0.1B без head.weight (во временной папке), поэтому гейт не
зависит от личного файла rwkv7-0.4b-embed-*.pth. Проверяется: модель загружена, lm_head_missing,
body() побитно равен body() полной модели, model(...) / loss / sequential.value_and_grad отказывают;
у полного файла флаг False и логиты есть.

    python -m pytest -q tests/test_headless_pth.py
"""
import os, tempfile, zipfile
import pytest
import mlx.core as mx
import rwkv_metal as rk
from rwkv_metal.lora import sequential as seq

PTH = os.path.expanduser(os.environ.get(
    "RWKV_PTH", "~/Develop/SwiftRWKV/.testdata/RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth"))
pytestmark = pytest.mark.skipif(not os.path.exists(PTH), reason="нет World 0.1B .pth")


@pytest.fixture(scope="module")
def pair():
    import importlib; convert = importlib.import_module("rwkv_metal.model.convert")
    full, _ = rk.load_pretrained(PTH, verbose=False)
    z = convert.load_pth(PTH)
    orig = convert.load_pth
    convert.load_pth = lambda p: {k: v for k, v in z.items() if k != "head.weight"}
    try:
        headless, _ = rk.load_pretrained(PTH, verbose=False)
    finally:
        convert.load_pth = orig
    return full, headless


def test_loads_and_flags(pair):
    full, headless = pair
    assert headless is not None and headless.lm_head_missing is True
    assert full.lm_head_missing is False
    assert "lm_head_missing" not in dict(full)            # не параметр: в сохранение не попадает


def test_body_equal(pair):
    full, headless = pair
    x = mx.array([[11, 22, 33, 44, 55, 66, 77]])
    a, b = full.body(x), headless.body(x)
    assert mx.array_equal(a, b).item()


def test_head_paths_refuse(pair):
    _, headless = pair
    x, y = mx.array([[1, 2, 3, 4]]), mx.array([[2, 3, 4, 5]])
    for f in (lambda: headless(x), lambda: headless.loss(x, y),
              lambda: seq.value_and_grad(headless, x, y)):
        with pytest.raises(ValueError):
            f()
    # голова и лосс кусками (_loss_chunked) -- мимо __call__: отказ обязан быть в самом loss
    headless._loss_chunk = 2
    try:
        with pytest.raises(ValueError):
            headless.loss(x, y)
    finally:
        headless._loss_chunk = None


def test_full_has_logits(pair):
    full, _ = pair
    assert full(mx.array([[1, 2, 3]])).shape == (1, 3, full.config.vocab_size)
