"""Упаковка документов в строки без паддинга до общей длины (12.12).

Каждый документ занимает ceil(n / 16) * 16 позиций строки (кусок ядра WKV -- 16):
начало документа всегда на границе куска, хвост куска -- паддинг (маска 0, вес 0),
нейтральный для рекуррентности. На первом токене документа модель сбрасывает
состояние WKV и оба сдвига (`RWKV7X070.body(doc_start=...)`). Строка вмещает
столько документов, сколько влезает в T (первый подходящий, по убыванию длины).

Цена против правого паддинга до самого длинного в батче: паддинг здесь -- меньше
16 позиций на документ плюс недобор строк, а не (max - n) на каждый документ.

    batch = pack_documents(docs, T=1024)        # docs: списки токенов
    loss = model.loss(batch.x, batch.y, weights=batch.weights,
                      mask=batch.mask, doc_start=batch.doc_start)
"""
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import mlx.core as mx

CHUNK = 16


@dataclass
class PackedBatch:
    x: mx.array          # [B, T] int32 -- входы
    y: mx.array          # [B, T] int32 -- цели (следующий токен документа)
    mask: mx.array       # [B, T] float32 -- 1 у реальных позиций
    weights: mx.array    # [B, T] float32 -- вес лосса (0 на паддинге)
    doc_start: mx.array  # [B, T] bool -- первая позиция документа
    spans: list          # [(строка, начало, длина)] -- где лежит каждый документ
    real_tokens: int
    slots: int           # B * T


def _slots(n: int) -> int:
    return -(-n // CHUNK) * CHUNK


def pack_documents(docs: Sequence[Sequence[int]], T: int,
                   weights: Optional[Sequence[Sequence[float]]] = None,
                   rows: Optional[int] = None, sort: bool = True) -> PackedBatch:
    """docs -- токены документов; из документа длины n получается n - 1 пар (x, y).
    weights -- по выбору, вес на каждую ЦЕЛЬ документа (длина n - 1), например 0 на
    промпте. T должно делиться на 16; документ длиннее T + 1 -- ошибка (резать --
    решение вызывающего: разрыв документа меняет задачу). rows -- число строк
    (по умолчанию сколько понадобилось)."""
    assert T % CHUNK == 0, f"T={T} должно делиться на {CHUNK}"
    lens = [len(d) - 1 for d in docs]
    assert all(1 <= n <= T for n in lens), "документ короче 2 токенов или длиннее T + 1"
    order = sorted(range(len(docs)), key=lambda i: -lens[i]) if sort else list(range(len(docs)))
    fill: List[int] = []
    place = {}
    for i in order:
        need = _slots(lens[i])
        for r, used in enumerate(fill):
            if used + need <= T:
                place[i] = (r, used)
                fill[r] = used + need
                break
        else:
            place[i] = (len(fill), 0)
            fill.append(need)
    B = len(fill) if rows is None else rows
    assert len(fill) <= B, f"не влезает в {B} строк: нужно {len(fill)}"
    x = np.zeros((B, T), np.int32); y = np.zeros((B, T), np.int32)
    mask = np.zeros((B, T), np.float32); wt = np.zeros((B, T), np.float32)
    start = np.zeros((B, T), bool)
    spans = []
    for i in range(len(docs)):
        r, s = place[i]
        n = lens[i]
        d = np.asarray(docs[i], np.int32)
        x[r, s:s + n] = d[:-1]; y[r, s:s + n] = d[1:]
        mask[r, s:s + n] = 1.0
        wt[r, s:s + n] = 1.0 if weights is None else np.asarray(weights[i], np.float32)
        start[r, s] = True
        spans.append((r, s, n))
    return PackedBatch(mx.array(x), mx.array(y), mx.array(mask), mx.array(wt), mx.array(start),
                       spans, int(sum(lens)), B * T)


def pad_documents(docs: Sequence[Sequence[int]], T: Optional[int] = None) -> PackedBatch:
    """Для сравнения: по документу на строку, правый паддинг до самого длинного
    (кратного 16). doc_start не нужен (документ один на строку)."""
    lens = [len(d) - 1 for d in docs]
    T = T or _slots(max(lens))
    B = len(docs)
    x = np.zeros((B, T), np.int32); y = np.zeros((B, T), np.int32)
    mask = np.zeros((B, T), np.float32)
    for i, d in enumerate(docs):
        n = lens[i]; d = np.asarray(d, np.int32)
        x[i, :n] = d[:-1]; y[i, :n] = d[1:]; mask[i, :n] = 1.0
    start = np.zeros((B, T), bool); start[:, 0] = True
    return PackedBatch(mx.array(x), mx.array(y), mx.array(mask), mx.array(mask), mx.array(start),
                       [(i, 0, n) for i, n in enumerate(lens)], int(sum(lens)), B * T)
