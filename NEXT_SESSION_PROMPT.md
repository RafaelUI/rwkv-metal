# Промт для следующей сессии: после переноса идей rwkv_lightning_cuda (ночь 11→12.12)

Работаем над моими проектами на Mac (M4 Air, 16 ГБ, без вентилятора, от сети). Отвечай по-русски.
Доступ к Mac — через MacOS-MCP Shell (вызов ждёт до ~4 мин): долгое — `nohup ... &`, ждать через
`sleep` (если < 4 мин) или запланированные задачи («будильник» — это они), лучше задачи.

## Проекты и состояние
- `~/Develop/rwkv-metal` — Python/MLX, ветка **`mlx-0.32.5`** (в `main` не влита, не публиковалась,
  версия 0.4.2). **Сначала прочитай `HANDOFF_mlx_0.32.5.md`, раздел «Ночь 11→12 декабря»** — там
  всё сделанное, замеры и что решать мне.
  Незакоммиченные удаления `runs/ru60m_curriculum/*.json` — мои, не трогать и не коммитить.
- `~/Develop/SwiftRWKV` — мой Swift-фреймворк (mlx-swift 0.31.x, обновлять не планирую).
- venv: `.venv` — MLX 0.31.2 (+ torch 2.13, нужен гейту `test_official_state`), `.venv-mlx0325` —
  MLX 0.32.5 (работаем в нём).
- Эталон CUDA: github.com/Alic-Li/rwkv_lightning_cuda (лицензии в корне нет — идеи, не код).

## Что появилось 12.12 (всё за флагами, по умолчанию выключено)
- `rwkv7_x070.W_IN_KERNEL` (`RWKV_W_IN_KERNEL=1`) — w из сырого значения внутри ядра, fp32;
  `wkv7_checkpoint.NATIVE_INPUTS` (`WKV_NATIVE_INPUTS=1`) — входы ядра без fp32-копий (побитно то же).
- Упаковка документов: `pretrain/packing.pack_documents`, `body/loss(…, mask, doc_start, weights)`,
  ядро `docs=True` (сброс по кускам 16).
- `lora/sequential.value_and_grad_tchunk`, `LoRAConfig.t_chunk`, `StateTuneConfig.t_chunk`.
- Веса лосса, unlikelihood (`weighted_token_loss`), `lora/segments.py` (JSONL с сегментами).
- `model/official_state.py` — официальный `time_state .pth` (раскладка = наша).
- Гейты: `test_wkv_w_raw`, `test_wkv_docs`, `test_pack_model`, `test_tchunk`, `test_segments`,
  `test_official_state`. Прогон всех: 30 зелёных, 7 красных из-за отсутствующих файлов
  (`/tmp/reduction_new.rwkvq`, `WKV-kvant/files_0110/0p4b_*`, `1p5b_compression.rwkvq`, старый
  отпечаток `0p1b_reduction.rwkvq` в `test_state_tuning`) — не регрессии; с каждым флагом так же.

## Правила (прежние)
- Правку оставляем, только если замер показывает выигрыш по скорости или памяти (или по точности,
  если цена нулевая). Нет выигрыша — записать число и откатить/оставить выключенным флагом.
- Память — только системно: `/usr/bin/time -l` → peak memory footprint. Перед замером скорости —
  `sysctl vm.swapusage`. Безвентиляторный: замеры по одному, плечи вперемешку, < 5% — шум; без
  checkpoint шаг pretrain плывёт от нагрева на 15% между раундами — сравнивать внутри раунда.
- Модели для обучения не раздувать: 12×256×16k; можно 12×384, 18×384, 18×448. Большие базы — только
  `.rwkvq` (1.5B/2.9B; локально есть 1.5B, 2.9B, 7.2B в пресете COMPRESSION).
- Коммит перед каждой крупной правкой. Новое поведение — за флагом, по умолчанию выключено.
- Гейты: `.venv-mlx0325/bin/python experiments/run_gates.py OUT.jsonl` (~2 мин). Новые — в стиле
  проекта: отрицательный контроль, мутации, допуск — по замеренному полу шума.
- Ночью — запланированные задачи + процессы в фон, в конце — обновить HANDOFF; если контекст на
  пределе — написать промт для следующей сессии.

## Модели и данные
- World 0.1B: `~/Develop/SwiftRWKV/.testdata/RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth`
- g1d 0.4B: `~/Develop/WKV-kvant/rwkv7-g1d-0.4b-20260210-ctx8192.pth`
- g1l 1.5B `.rwkvq`: `~/Develop/tests/rwkv7-g1l-1.5b-ctx34304.rwkvq`
- g1l 2.9B `.rwkvq`: `~/Develop/Synapse/Models/rwkv7-2.9b-g1l/rwkv7-g1l-2.9b-ctx34304.rwkvq`
- Текст: `~/Develop/WKV-kvant/gguf_0310/calib_gptq600.txt` (англ. веб, 0.3М токенов);
  длинные документы — `~/Develop/state-composition/data/loogle/longdep_qa.jsonl` (140 док., 16.5М
  символов; кэш 16k-словаря `ab_wfp32_pretrain.py --cache`).

## Задачи по приоритету

### 1. Решения по флагам (сначала спросить меня)
- `W_IN_KERNEL` по умолчанию + перенос в SwiftRWKV одним шагом (`RWKVBlock.swift:210`,
  `X070Backbone.swift:1182`, `X070Generation.swift:283`): LoRA в своих условиях без разницы, смена
  условий стоит ~0.002; state-tuning с fp32 w лучше на 0.0011. Пересобрать эталоны SwiftRWKV.
- `NATIVE_INPUTS` — включить или убрать (выигрыша нет, побитно то же).
- Pretrain: длинный прогон (например 12×256, 3–5k шагов) с `W_IN_KERNEL` против прежнего — за 400
  шагов разница +0.001 в пользу прежнего при разбросе сидов 0.018, это не ответ.

### 2. Разреженный FFN на декоде (SwiftRWKV)
84% нулей после ReLU² на 0.1B/0.4B/1.5B (`experiments/probe_ffn_sparsity.py`). Ядро down-проекции,
читающее только строки ненулевых каналов (сжатая `.rwkvq`-матрица value), замер декода.

### 3. Доделать упаковку и куски по T
- Упаковка для эмбеддингов/реранкера (`embedding/sequential.py`, пулинг по концу документа из `spans`);
  замер на ragged-батчах эмбеддингов.
- `t_chunk` с упаковкой; `trace_stride` в `t_chunk` (входы блоков на всю длину — остаток роста
  памяти с T: 1.5B T8192 кусок 512 — 6.1 ГБ).

### 4. Дистилляция: `teacher_logp` (reverse-KL на отрезке, клип преимущества 2 ната)
`include/rwkv/bf16_training/span_rkl.hpp`, `src/training/README.md` у них; отрезок через границу
куска — поровну по токенам. Поверх `lora/segments.py`.

### 5. Инференс (SwiftRWKV / Synapse) — по мере надобности
Кэш префиксов (SHA-256 префикса, LRU, диск), стоп-строки через границы токенов, неполные UTF-8 при
стриминге; импорт официального state в SwiftRWKV (формат и раскладка — как в `official_state.py`).

## Не делать
- MiSS и NoRA; квантизацию (свой `.rwkvq`), CUDA Graph, NCCL/HIP, роутер; Chunk-DPLR префилл;
  `async_eval` и `math_mode` — уже замерены.
