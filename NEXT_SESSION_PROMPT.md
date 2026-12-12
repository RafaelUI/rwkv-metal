# rwkv-metal после 0.5.0 (12.12.2026)

Обязательной работы в rwkv-metal нет: 0.5.0 подготовлен (ветка `mlx-0.32.5`), записка —
`HANDOFF_mlx_0.32.5.md` (разделы «Ночь 11→12 декабря» и «12.12 днём»).
**Следующая сессия — SwiftRWKV: `~/Develop/SwiftRWKV/NEXT_SESSION_PROMPT.md`.**

Отложенное в rwkv-metal (по желанию, по приоритету):
1. Длинный pretrain A/B (12×256, 3–5k шагов) прежнего пути против `W_IN_KERNEL` — за 400 шагов
   ответа нет (+0.001 при разбросе сидов 0.018).
2. Упаковка для эмбеддингов/реранкера (`embedding/sequential.py`, пулинг по `spans`); `t_chunk` с
   упаковкой; `trace_stride` в `t_chunk` (1.5B T8192 кусок 512 — ещё 6.1 ГБ).
3. `teacher_logp` (reverse-KL на отрезке, клип 2 ната) поверх `lora/segments.py` — к дистилляции.
4. Красные 7 гейтов — восстановить файлы (`/tmp/reduction_new.rwkvq`,
   `WKV-kvant/files_0110/0p4b_*`, `1p5b_compression.rwkvq`, отпечаток `0p1b_reduction.rwkvq`).

Правила, модели и данные — как в начале `HANDOFF_mlx_0.32.5.md` и в промте SwiftRWKV.
