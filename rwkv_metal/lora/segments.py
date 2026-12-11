"""Обучающие примеры из сегментов (12.12): маска и вес лосса по кускам текста.

Формат JSONL (как у rwkv_lightning_cuda, без teacher_logp):

    {"segments": [{"text": "Вопрос: ...", "train": false},
                  {"text": "Ответ: ...", "weight": 1.0},
                  {"text": "плохой ответ", "weight": -0.5}],
     "end_target": 0}

* сегменты токенизируются по отдельности и склеиваются;
* вес цели t (предсказание токена t + 1) -- вес сегмента, которому принадлежит
  токен t + 1: `weight` (по умолчанию 1.0), 0 при `"train": false`;
  отрицательный вес -- мягкий unlikelihood (rwkv7_x070.weighted_token_loss);
* `end_target` -- токен конца (у World -- 0) дописывается в конец как цель с весом 1.

`teacher_logp` (reverse-KL к учителю на отрезке) не поддержан -- поле игнорируется.
Результат -- (токены, веса целей) на пример; дальше -- pack_documents(docs, T, weights).
"""
import json
from typing import List, Sequence, Tuple


def example_from_segments(segments: Sequence[dict], encode, end_target=None
                          ) -> Tuple[List[int], List[float]]:
    toks: List[int] = []
    tok_w: List[float] = []          # вес токена как цели
    for seg in segments:
        ids = list(encode(seg["text"]))
        w = float(seg.get("weight", 1.0)) if seg.get("train", True) else 0.0
        toks += ids
        tok_w += [w] * len(ids)
    if end_target is not None:
        toks.append(int(end_target))
        tok_w.append(1.0)
    return toks, tok_w[1:]           # цель t -- токен t + 1


def load_segments_jsonl(path: str, encode, max_tokens: int = 0
                        ) -> Tuple[List[List[int]], List[List[float]]]:
    """Все примеры файла: (docs, weights) для pack_documents. max_tokens > 0 --
    пример длиннее обрезается справа (с весами)."""
    docs, wts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            t, w = example_from_segments(r["segments"], encode, r.get("end_target"))
            if max_tokens and len(t) > max_tokens:
                t, w = t[:max_tokens], w[:max_tokens - 1]
            if len(t) >= 2:
                docs.append(t); wts.append(w)
    return docs, wts
