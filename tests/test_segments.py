"""Гейт: веса целей из сегментов (lora/segments.py) выровнены с токенами.

Цель t -- токен t + 1; её вес -- вес сегмента этого токена (0 при train=false);
end_target -- последняя цель с весом 1. Отрицательный контроль: сдвиг на один
(вес по токену t, а не t + 1) обязан дать другой список.

    python -m pytest -q tests/test_segments.py
"""
import json, os, tempfile

from rwkv_metal.lora.segments import example_from_segments, load_segments_jsonl
from rwkv_metal.pretrain.packing import pack_documents


def enc(text):                      # токенизатор-игрушка: символ -> код
    return [ord(c) for c in text]


def test_alignment():
    segs = [{"text": "ab", "train": False}, {"text": "cde", "weight": 2.0},
            {"text": "f", "weight": -0.5}]
    toks, w = example_from_segments(segs, enc, end_target=0)
    assert toks == [97, 98, 99, 100, 101, 102, 0]
    # цели: b c d e f <eos>
    assert w == [0.0, 2.0, 2.0, 2.0, -0.5, 1.0], w
    wrong = [0.0, 0.0, 2.0, 2.0, 2.0, -0.5]          # вес по токену t, а не t + 1
    assert w != wrong


def test_jsonl_and_packing():
    rows = [{"segments": [{"text": "hello ", "train": False}, {"text": "world"}], "end_target": 0},
            {"segments": [{"text": "x" * 40}]}]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    try:
        docs, wts = load_segments_jsonl(f.name, enc)
    finally:
        os.unlink(f.name)
    assert [len(d) for d in docs] == [12, 40]
    pb = pack_documents(docs, 64, weights=wts)
    w = pb.weights.tolist(); y = pb.y.tolist()
    r, s, n = pb.spans[0]
    # первые 5 целей -- внутри "hello " (train=false), дальше -- "world" и конец
    assert w[r][s:s + n] == [0.0] * 5 + [1.0] * 6
    assert y[r][s + n - 1] == 0
