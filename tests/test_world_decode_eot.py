"""Гейт: WorldTokenizer.decode пропускает токен 0 (конец текста, байтов у него нет) -- 31.12.
Цикл генерации из docs/inference.md до правки дописывал 0 перед break, и decode падал (KeyError: 0).
Прочие неизвестные id -- по-прежнему KeyError (молча терять их нельзя).

    python -m pytest -q tests/test_world_decode_eot.py
"""
import pytest
from rwkv_metal.tokenizer import WorldTokenizer

tok = WorldTokenizer()


def test_eot_skipped():
    ids = tok.encode("Привет, мир! Hello.")
    assert 0 not in ids
    assert tok.decode(ids + [0]) == tok.decode(ids) == "Привет, мир! Hello."
    assert tok.decode([0]) == ""
    assert tok.decode(ids[:3] + [0] + ids[3:]) == tok.decode(ids)


def test_unknown_id_still_fails():
    bad = max(tok.idx2token) + 1
    with pytest.raises(KeyError):
        tok.decode([bad])
