"""
wkv7_checkpoint.py — full-sequence Metal kernel
================================================
Forward и backward — по ОДНОМУ GPU-вызову на весь T.
Убирает N Python-итераций + mx.eval() и N GPU sync-точек.

Ключевые идеи:
  Forward:  один kernel, обрабатывает все T токенов,
            сохраняет h после каждых CHUNK=16 токенов → h_checkpoints[B,H,N,D,D]

  Backward: один kernel, внешний цикл по N чанкам (GPU-side),
            читает h_checkpoints[c] вместо реконструкции с нуля
            → стабильно численно (только 16 шагов /w за чанк, не 512;
              32 признан community нестабильным для backward на высокой размерности)

Результат: 1.73× ускорение vs v2 chunked (T=512, медиана 40 итераций)
"""
import os

import mlx.core as mx

HEAD_SIZE = 64
CHUNK = 16

# ── Kernel tuning knobs (measured, see experiments/bench_fwd_variants.py and
#    experiments/bench_bwd_variants.py) ──────────────────────────────────────
# ACC_FWD / ACC_BWD: split each 64-long dot product into N independent
#   accumulators. The kernel is latency-bound on dependent FMA chains, not on
#   ALU throughput or bandwidth (measured: ~0.08 TFLOPS, ~5 GB/s achieved), so
#   breaking the chains is what buys speed. Reassociates the sums, changing
#   results by ~4e-8 -- far under the 1e-5 golden-test bar.
# TILE_BWD: rows of the backward `accum` scratch. 64 = the original single-pass
#   reduction (18.2 KB threadgroup memory); 16 cuts it to 6.2 KB. Worth ~10%.
ACC_FWD = 8
ACC_BWD = 4
TILE_BWD = 16

_fwd_cache: dict = {}
_bwd_cache: dict = {}

# ── Входы ядра в собственном типе (12.12), ПО ВЫБОРУ ─────────────────────────
# Раньше каждый вход (r, w, k, v, a, b) перед ядром приводился к fp32 отдельной
# операцией MLX: для bf16/fp16-модели это шесть копий [B, T, H, 64] в fp32 на
# прямой проход и столько же на обратный. Ядро и так читает значение в float
# (`a_sh[dv] = a[...]`), поэтому bf16 -> float внутри ядра даёт те же биты, что
# astype снаружи: выход и градиенты ПОБИТНО прежние (гейт tests/test_wkv_w_raw.py).
# По умолчанию выключено (поведение прежнее); флаг читается на каждый вызов.
NATIVE_INPUTS = os.environ.get("WKV_NATIVE_INPUTS", "0") != "0"

# ── Градиенты обратного ядра v3 сразу в типе примала (31.12), ПО ВЫБОРУ ─────────
# Раньше ядро отдавало dr/dw/dk/dv/da/db в fp32, и run_bwd приводил каждый к типу примала
# (шесть копий [B, T, H, 64]). С флагом ядро пишет их в тип примала само (выходы v3 -- только
# присваивание, накоплений нет; dh_in остаётся fp32): то же округление float -> bf16, что у astype.
# Только для ядра v3. Флаг читается на каждый вызов (при трассировке mx.compile).
NATIVE_GRADS = os.environ.get("WKV_NATIVE_GRADS", "0") != "0"

# ── Затухание w из сырого значения внутри ядра (12.12), ПО ВЫБОРУ ──────────────
# При w_raw=True вход `w` -- значение ДО активации (w0 + B(tanh(A(xw))) в x070),
# ядро само считает w = exp(-e^-0.5 * sigmoid(raw)) в fp32, а обратное ядро
# отдаёт градиент по сырому значению (dw * dw/draw). Формула сигмоиды -- как в
# MLX (unary_ops.h, Sigmoid), экспонента -- precise: прямой проход совпадает с
# путём rwkv7_x070.W_FP32 (w в fp32, посчитанный операциями MLX).
# Идея -- rwkv_lightning_cuda (effective_w в rwkv7_statepassing_clampw.cu);
# код свой. Паддинг для сырого значения -- W_RAW_PAD: sigmoid(-60) ~ 9e-27,
# w = exp(-5e-27) = 1.0f ровно, градиент ~ 0.
W_RAW_PAD = -60.0

_W_HELPERS = r"""
inline float wkv_sig(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : 1.0f - y;
}
inline float wkv_decay(float x) { return metal::precise::exp(-0.606531f * wkv_sig(x)); }
"""


# ── Упаковка документов в строку (12.12), ПО ВЫБОРУ ─────────────────────────────
# docs=True: ядро получает `reset` [B, N] (int32, N = T/16) -- 1, если кусок c
# начинает новый документ. Тогда в начале куска состояние берётся заново из h_in
# (нули или подключённое начальное состояние), а в обратном ядре градиент по
# состоянию на этой границе уходит в dh_in и дальше влево не течёт. Документы
# выравниваются на границу куска (хвост -- паддинг маской, w = 1): так обратной
# реконструкции h_prev = (h - ...)/w не нужно переходить через сброс -- каждый
# кусок стартует со своего сохранённого чекпоинта. Сброс в куске 0 ничего не
# меняет (он и так стартует с h_in). Идея -- rwkv_lightning_cuda (offsets,
# doc_start, doc_initial_state); там сброс потокенный, здесь -- по кускам.


def _docs_fwd(src):
    return _sub1(src, """    for (uint c=0; c<N_CHUNKS_C; c++) {
        for (uint t=0; t<CHUNK_C; t++) {""", """    for (uint c=0; c<N_CHUNKS_C; c++) {
        if (c > 0 && reset[bi*N_CHUNKS_C + c] != 0)
            for (uint dk=0; dk<HEAD_SIZE_C; dk++) h_row[dk] = h_in[hb+dk];
        for (uint t=0; t<CHUNK_C; t++) {""")


def _docs_bwd(src, row, base, idx):
    """Граница документа в обратном ядре: градиент строки `row` -> dh_in (+=,
    выход обнулён init_value), дальше влево -- ноль."""
    plus = " + " if row == "dst" else "+"     # v2 пишет `hrow + j`, v1 -- `hb+dk`
    old = f"""        }}
    }}
    for (uint {idx}=0; {idx}<HEAD_SIZE_C; {idx}++) dh_in_out[{base}{plus}{idx}] = {row}[{idx}];"""
    zero_t = " dstT[j] = 0.0f;" if row == "dst" else ""
    new = f"""        }}
        if (c > 0 && reset[{"bidx" if row == "dst" else "bi"}*N_CHUNKS_C + (uint)c] != 0) {{
            for (uint {idx}=0; {idx}<HEAD_SIZE_C; {idx}++) {{
                dh_in_out[{base}+{idx}] += {row}[{idx}]; {row}[{idx}] = 0.0f;{zero_t if idx == "j" else ""}
            }}
        }}
    }}
    for (uint {idx}=0; {idx}<HEAD_SIZE_C; {idx}++) dh_in_out[{base}+{idx}] += {row}[{idx}];"""
    return _sub1(src, old, new)


def _ins(xs, native):
    """Входы ядра: fp32-копии (как было) либо как есть (NATIVE_INPUTS)."""
    if native:
        return list(xs)
    return [x.astype(mx.float32) for x in xs]

def _sub1(src, old, new):
    """Подстановка ровно одного вхождения: правка исходника ядра не должна
    молча промахнуться (иначе w_raw-ядро стало бы обычным)."""
    assert src.count(old) == 1, (old, src.count(old))
    return src.replace(old, new)


# Загрузка w в обратном ядре при w_raw: тот же w, что в прямом (те же операции --
# те же биты, иначе реконструкция h_prev = (h - ...)/w разойдётся), и множитель
# цепного правила d w / d raw = -0.606531 * w * s * (1 - s), как в vjp MLX.
_W_RAW_LOAD = ("float _wr = (float)w[base+{i}]; float _s = wkv_sig(_wr); "
               "float _w = metal::precise::exp(-0.606531f * _s); w_sh[{i}] = _w; "
               "float wfac = -0.606531f * _w * (_s * (1.0f - _s));")


def _get_ckpt_fwd(H: int, T: int, w_raw: bool = False, docs: bool = False):
    key = (H, T, w_raw, docs)
    if key in _fwd_cache: return _fwd_cache[key]
    N = T // CHUNK
    hdr = f"""
constant uint HEAD_SIZE_C = {HEAD_SIZE};
constant uint T_C         = {T};
constant uint CHUNK_C     = {CHUNK};
constant uint N_CHUNKS_C  = {N};
constant uint H_C         = {H};
constant uint ACC_C       = {ACC_FWD};
"""
    src = r"""
    // dv индексирует поток ВНУТРИ threadgroup (запуск: grid=(B*H, D),
    // threadgroup=(1, D)), поэтому берём thread_position_in_threadgroup --
    // нужно для стейджинга ниже.
    uint dv  = thread_position_in_threadgroup.y;
    uint bhi = threadgroup_position_in_grid.x;
    uint bi  = bhi / H_C, hi = bhi % H_C;

    // a/w/k/b/r одинаковы для всех 64 потоков threadgroup'а: без стейджинга
    // каждое значение читалось из глобальной памяти 64 раза (по разу на
    // поток). Замер: это стоило ПОЛОВИНЫ времени forward-ядра.
    threadgroup float a_sh[HEAD_SIZE_C], w_sh[HEAD_SIZE_C], k_sh[HEAD_SIZE_C];
    threadgroup float b_sh[HEAD_SIZE_C], r_sh[HEAD_SIZE_C];

    float h_row[HEAD_SIZE_C];
    uint hb = (bi*H_C+hi)*HEAD_SIZE_C*HEAD_SIZE_C + dv*HEAD_SIZE_C;
    for (uint dk=0; dk<HEAD_SIZE_C; dk++) h_row[dk] = h_in[hb+dk];

    for (uint c=0; c<N_CHUNKS_C; c++) {
        for (uint t=0; t<CHUNK_C; t++) {
            uint base = ((bi*T_C + c*CHUNK_C + t)*H_C + hi)*HEAD_SIZE_C;

            a_sh[dv]=a[base+dv]; w_sh[dv]=w[base+dv]; k_sh[dv]=k[base+dv];
            b_sh[dv]=b[base+dv]; r_sh[dv]=r[base+dv];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // ACC_C независимых аккумуляторов вместо одной цепочки из 64
            // зависимых FMA (ядро latency-bound, см. заметку у ACC_FWD).
            float sacc[ACC_C];
            for (uint i=0; i<ACC_C; i++) sacc[i] = 0.0f;
            for (uint dk=0; dk<HEAD_SIZE_C; dk+=ACC_C)
                for (uint i=0; i<ACC_C; i++) sacc[i] += h_row[dk+i]*a_sh[dk+i];
            float sa = 0.0f;
            for (uint i=0; i<ACC_C; i++) sa += sacc[i];
            sa_out[base+dv] = sa;

            float vv = v[base+dv];
            for (uint dk=0; dk<HEAD_SIZE_C; dk++)
                h_row[dk] = w_sh[dk]*h_row[dk] + vv*k_sh[dk] + sa*b_sh[dk];

            float yacc[ACC_C];
            for (uint i=0; i<ACC_C; i++) yacc[i] = 0.0f;
            for (uint dk=0; dk<HEAD_SIZE_C; dk+=ACC_C)
                for (uint i=0; i<ACC_C; i++) yacc[i] += h_row[dk+i]*r_sh[dk+i];
            float y = 0.0f;
            for (uint i=0; i<ACC_C; i++) y += yacc[i];
            out[base+dv] = y;

            // Барьер перед следующей итерацией: соседний t перезапишет *_sh,
            // пока кто-то ещё читает текущие значения.
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Сохраняем h-checkpoint после каждого чанка
        uint ckb = ((bi*H_C+hi)*N_CHUNKS_C + c)*HEAD_SIZE_C*HEAD_SIZE_C + dv*HEAD_SIZE_C;
        for (uint dk=0; dk<HEAD_SIZE_C; dk++) h_checkpoints[ckb+dk] = h_row[dk];
    }
    for (uint dk=0; dk<HEAD_SIZE_C; dk++) h_out[hb+dk] = h_row[dk];
"""
    if w_raw:
        src = _sub1(src, "w_sh[dv]=w[base+dv];", "w_sh[dv]=wkv_decay((float)w[base+dv]);")
        hdr += _W_HELPERS
    if docs:
        src = _docs_fwd(src)
    kern = mx.fast.metal_kernel(
        name=f"wkv7_ckpt_fwd_H{H}_T{T}" + ("_wraw" if w_raw else "") + ("_docs" if docs else ""),
        input_names=["r","w","k","v","a","b","h_in"] + (["reset"] if docs else []),
        output_names=["out","h_out","sa_out","h_checkpoints"],
        header=hdr, source=src,
    )
    _fwd_cache[key] = kern
    return kern

def _get_ckpt_bwd(H: int, T: int, w_raw: bool = False, docs: bool = False):
    key = (H, T, w_raw, docs)
    if key in _bwd_cache: return _bwd_cache[key]
    N = T // CHUNK
    hdr = f"""
constant uint HEAD_SIZE_C = {HEAD_SIZE};
constant uint T_C         = {T};
constant uint CHUNK_C     = {CHUNK};
constant uint N_CHUNKS_C  = {N};
constant uint H_C         = {H};
constant uint ACC_C       = {ACC_BWD};
constant uint TS_C        = {TILE_BWD};
"""
    src = r"""
    uint dv  = thread_position_in_threadgroup.x;
    uint bhi = threadgroup_position_in_grid.x;
    uint bi  = bhi / H_C, hi = bhi % H_C;

    // accum тайлится по индексу потока-источника: [TS_C][64] вместо [64][64].
    // 64x64 float = 16 КБ threadgroup-памяти на группу из всего 64 потоков;
    // TS_C=16 срезает это до 4 КБ (+9 векторов = 6.2 КБ против 18.2 КБ).
    threadgroup float accum[TS_C][HEAD_SIZE_C];
    threadgroup float k_sh[HEAD_SIZE_C], v_sh[HEAD_SIZE_C], r_sh[HEAD_SIZE_C];
    threadgroup float w_sh[HEAD_SIZE_C], a_sh[HEAD_SIZE_C], b_sh[HEAD_SIZE_C];
    threadgroup float dy_sh[HEAD_SIZE_C], sa_sh[HEAD_SIZE_C], dsa_sh[HEAD_SIZE_C];

    float C_row[HEAD_SIZE_C], h_row[HEAD_SIZE_C];
    uint hb = (bi*H_C+hi)*HEAD_SIZE_C*HEAD_SIZE_C + dv*HEAD_SIZE_C;
    for (uint dk=0; dk<HEAD_SIZE_C; dk++) C_row[dk] = d_h_out[hb+dk];

    // Транспонирующая редукция out[dv] = sum_s VAL_s[dv], тайлами по TS_C
    // потоков-источников. Обе фазы держат все 64 потока занятыми: значения
    // строки считаются из регистров, а суммирование по столбцу ведут все.
    // ACC_C независимых аккумуляторов разрывают цепочку зависимых FMA.
#define TILED_REDUCE(RESULT, WRITE_EXPR)                                      \
    {                                                                         \
        float _acc[ACC_C];                                                    \
        for (uint _i=0; _i<ACC_C; _i++) _acc[_i] = 0.0f;                      \
        for (uint t0 = 0; t0 < HEAD_SIZE_C; t0 += TS_C) {                     \
            if (dv >= t0 && dv < t0 + TS_C) {                                 \
                uint loc = dv - t0;                                           \
                for (uint dk = 0; dk < HEAD_SIZE_C; dk++)                     \
                    accum[loc][dk] = (WRITE_EXPR);                            \
            }                                                                 \
            threadgroup_barrier(mem_flags::mem_threadgroup);                  \
            for (uint s = 0; s < TS_C; s += ACC_C)                            \
                for (uint _i = 0; _i < ACC_C; _i++)                           \
                    _acc[_i] += accum[s+_i][dv];                              \
            threadgroup_barrier(mem_flags::mem_threadgroup);                  \
        }                                                                     \
        RESULT = 0.0f;                                                        \
        for (uint _i=0; _i<ACC_C; _i++) RESULT += _acc[_i];                   \
    }

    for (int c=(int)N_CHUNKS_C-1; c>=0; c--) {
        // Загружаем точный h-checkpoint для этого чанка
        uint ckb = ((bi*H_C+hi)*N_CHUNKS_C+(uint)c)*HEAD_SIZE_C*HEAD_SIZE_C + dv*HEAD_SIZE_C;
        for (uint dk=0; dk<HEAD_SIZE_C; dk++) h_row[dk] = h_ckpts[ckb+dk];

        for (int t=(int)CHUNK_C-1; t>=0; t--) {
            uint base = ((bi*T_C+(uint)c*CHUNK_C+(uint)t)*H_C+hi)*HEAD_SIZE_C;

            k_sh[dv]=k[base+dv]; v_sh[dv]=v[base+dv]; r_sh[dv]=r[base+dv];
            w_sh[dv]=w[base+dv]; a_sh[dv]=a[base+dv]; b_sh[dv]=b[base+dv];
            dy_sh[dv]=d_out[base+dv]; sa_sh[dv]=sa_fwd[base+dv];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float dy_dv = dy_sh[dv];
            for (uint dk=0; dk<HEAD_SIZE_C; dk++) C_row[dk] += dy_dv*r_sh[dk];

            float _dsa[ACC_C], _dvv[ACC_C];
            for (uint i=0; i<ACC_C; i++) { _dsa[i]=0.0f; _dvv[i]=0.0f; }
            for (uint dk=0; dk<HEAD_SIZE_C; dk+=ACC_C)
                for (uint i=0; i<ACC_C; i++) {
                    _dsa[i] += C_row[dk+i]*b_sh[dk+i];
                    _dvv[i] += C_row[dk+i]*k_sh[dk+i];
                }
            float dsa_dv=0.0f, dv_val=0.0f;
            for (uint i=0; i<ACC_C; i++) { dsa_dv += _dsa[i]; dv_val += _dvv[i]; }
            dv_out[base+dv] = dv_val;
            dsa_sh[dv] = dsa_dv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // dr использует h_row ДО обновления
            float dr_val;
            TILED_REDUCE(dr_val, dy_sh[dv] * h_row[dk])
            dr_out[base+dv] = dr_val;

            // Обновление h делаем всеми потоками сразу (а не внутри тайла),
            // чтобы к редукции dw оно было завершено у каждого ровно один раз.
            float sa_dv=sa_sh[dv], v_dv=v_sh[dv];
            for (uint dk=0; dk<HEAD_SIZE_C; dk++)
                h_row[dk] = (h_row[dk]-v_dv*k_sh[dk]-sa_dv*b_sh[dk])/w_sh[dk];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float dw_val;
            TILED_REDUCE(dw_val, C_row[dk] * h_row[dk])
            dw_out[base+dv] = dw_val;

            float dk_val;
            TILED_REDUCE(dk_val, C_row[dk] * v_sh[dv])
            dk_out[base+dv] = dk_val;

            float da_val;
            TILED_REDUCE(da_val, dsa_sh[dv] * h_row[dk])
            da_out[base+dv] = da_val;

            float db_val;
            TILED_REDUCE(db_val, sa_sh[dv] * C_row[dk])
            db_out[base+dv] = db_val;

            for (uint dk=0; dk<HEAD_SIZE_C; dk++)
                C_row[dk] = C_row[dk]*w_sh[dk] + dsa_dv*a_sh[dk];

            // The next timestep overwrites the threadgroup arrays above. Wait
            // until every thread has finished reading the current w_sh/a_sh.
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint dk=0; dk<HEAD_SIZE_C; dk++) dh_in_out[hb+dk] = C_row[dk];
#undef TILED_REDUCE
"""
    if w_raw:
        src = _sub1(src, "w_sh[dv]=w[base+dv];", _W_RAW_LOAD.format(i="dv"))
        src = _sub1(src, "dw_out[base+dv] = dw_val;", "dw_out[base+dv] = dw_val * wfac;")
        hdr += _W_HELPERS
    if docs:
        src = _docs_bwd(src, "C_row", "hb", "dk")
    kern = mx.fast.metal_kernel(
        name=f"wkv7_ckpt_bwd_H{H}_T{T}" + ("_wraw" if w_raw else "") + ("_docs" if docs else ""),
        input_names=["r","w","k","v","a","b","h_ckpts","sa_fwd","d_out","d_h_out"]
                    + (["reset"] if docs else []),
        output_names=["dr_out","dw_out","dk_out","dv_out","da_out","db_out","dh_in_out"],
        header=hdr, source=src, atomic_outputs=False,
    )
    _bwd_cache[key] = kern
    return kern


# ── backward v2: порт схемы кернеля Бо Пэна (RWKV-CUDA/rwkv7_fast_fused) ────
# ЧТО МЕНЯЕТСЯ. Прежний backward держит СТРОКУ состояния (как forward) и
# потому вынужден считать dr/dw/dk/da/db МЕЖПОТОКОВЫМИ редукциями: пять
# TILED_REDUCE на каждый шаг времени, каждая -- запись в threadgroup-тайл
# и два барьера. Замер (bench_wkv_fwd_vs_bwd, B=1, T=512, H=32): backward
# 13.74 мс на слой против forward 2.03, то есть 6.8x при отношении по
# флопсам около 3x -- обвязка редукций стоит примерно столько же, сколько
# сама математика. По B backward масштабируется линейно (11.4-13.7 мс на
# последовательность на B=1..8), значит дело не в занятости.
#
# ИДЕЯ ПОРТА -- ТРАНСПОНИРОВАННОЕ СОСТОЯНИЕ. Поток держит не строку, а
# КОЛОНКУ: stT[j] = h[j][i]. Тогда dr[i] = sum_j h[j][i]*dy[j] и все
# остальные пять величин становятся скалярными произведениями ВНУТРИ
# потока с shared-векторами. Межпотоковая редукция остаётся ровно одна --
# dSb (нужна для da), один обмен через threadgroup вместо пяти.
# Цена -- регистры: три массива по 64 float (stT, dst, dstT) против двух.
#
# ЧТО НЕ ПЕРЕНОСИТСЯ ИЗ CUDA-ИСХОДНИКА. Кернель Бо принимает СЫРОЙ w и
# считает exp/сигмоиду внутри, отдавая dw уже по цепочке правила. У нас w
# приходит готовым множителем затухания, и dw_out -- производная по нему;
# формулу активации сюда тянуть НЕЛЬЗЯ, иначе градиент будет посчитан
# дважды. Проверяется гейтом паритета с v1.
#
# CHUNK ОСТАЁТСЯ 16 И ВВЕРХ НЕ ИДЁТ. Реконструкция hp = (h - k*v - b*sa)/w
# умножает ошибку на 1/w за шаг; w на обученной 1.5B не опускается ниже
# exp(-0.606531) = 0.545 (probe_w_distribution), то есть не более 1.83 за
# шаг и до ~1.2e4 за 16 шагов -- на fp32 это ~1e-3 относительной ошибки.
# При 32 накопление уходит за пределы типа; рекомендация автора (<=16)
# совпадает с этим счётом.
_bwd2_cache: dict = {}

# Рантайм-переключатель для A/B В ОДНОМ ПРОЦЕССЕ (закон 27): версия файла
# сравнивала бы две программы, а не две редакции правки. Читается на
# каждый вызов vjp.
# УМОЛЧАНИЕ ВКЛЮЧЕНО 24.08 решением владельца: v2 быстрее на 3.7% сквозного
# шага при ТОЙ ЖЕ памяти, а расхождение с v1 лежит на измеренном шумовом полу
# переассоциации (2.06e-3 против пола 1.99e-3, bench_wkv_bwd_v2_step_ab).
# WKV_BWD_V2=0 или ck.BWD_V2 = False возвращает прежнее ядро ДИНАМИЧЕСКИ --
# флаг читается на каждый вызов vjp, поэтому A/B живёт в одном процессе.
BWD_V2 = os.environ.get("WKV_BWD_V2", "1") != "0"


def _dot4(dst, expr_a, expr_b, n=HEAD_SIZE):
    """Скалярное произведение с четырьмя независимыми аккумуляторами.

    Кернель латентностно-связан на цепочках зависимых FMA (замер в шапке
    файла: ~0.08 ТФЛОП/с при полосе 5 ГБ/с), поэтому цепочку рвём. То же
    решение и та же причина, что у ACC_FWD/ACC_BWD в v1."""
    lines = [f"    float {dst}0=0.0f,{dst}1=0.0f,{dst}2=0.0f,{dst}3=0.0f;",
             f"    for (uint j=0; j<{n}; j+=4) {{"]
    for u in range(4):
        lines.append(f"        {dst}{u} += {expr_a.format(j=f'j+{u}')}"
                     f" * {expr_b.format(j=f'j+{u}')};")
    lines.append("    }")
    lines.append(f"    float {dst} = ({dst}0+{dst}1)+({dst}2+{dst}3);")
    return "\n".join(lines)


def _get_ckpt_bwd_v2(H: int, T: int, w_raw: bool = False, docs: bool = False):
    key = (H, T, w_raw, docs)
    if key in _bwd2_cache: return _bwd2_cache[key]
    N = T // CHUNK
    hdr = f"""
constant uint HEAD_SIZE_C = {HEAD_SIZE};
constant uint T_C         = {T};
constant uint CHUNK_C     = {CHUNK};
constant uint N_CHUNKS_C  = {N};
constant uint H_C         = {H};
"""
    src = r"""
    uint i    = thread_position_in_threadgroup.x;
    uint bhi  = threadgroup_position_in_grid.x;
    uint bidx = bhi / H_C, hi = bhi % H_C;

    threadgroup float r_sh[HEAD_SIZE_C], w_sh[HEAD_SIZE_C], k_sh[HEAD_SIZE_C];
    threadgroup float v_sh[HEAD_SIZE_C], a_sh[HEAD_SIZE_C], b_sh[HEAD_SIZE_C];
    threadgroup float dy_sh[HEAD_SIZE_C], sa_sh[HEAD_SIZE_C];
    threadgroup float dsb_sh[HEAD_SIZE_C];

    // stT[j] = h[j][i] -- КОЛОНКА состояния (в forward поток держит строку).
    // dst -- строка i градиента по состоянию, dstT -- его же колонка: обе
    // нужны, потому что dv/dSb берутся по строке, а dw/dk/db -- по колонке.
    float stT[HEAD_SIZE_C], dst[HEAD_SIZE_C], dstT[HEAD_SIZE_C];

    uint hbase = (bidx*H_C+hi)*HEAD_SIZE_C*HEAD_SIZE_C;
    uint hrow  = hbase + i*HEAD_SIZE_C;
    for (uint j=0; j<HEAD_SIZE_C; j++) {
        dst[j]  = d_h_out[hrow + j];
        dstT[j] = d_h_out[hbase + j*HEAD_SIZE_C + i];
    }

    for (int c=(int)N_CHUNKS_C-1; c>=0; c--) {
        // Точный чекпоинт чанка, колонкой i. Соседние потоки читают
        // соседние адреса (шаг по j -- внешний), то есть чтение
        // коалесцировано, несмотря на "транспонированность".
        uint ckb = ((bidx*H_C+hi)*N_CHUNKS_C+(uint)c)*HEAD_SIZE_C*HEAD_SIZE_C;
        for (uint j=0; j<HEAD_SIZE_C; j++)
            stT[j] = h_ckpts[ckb + j*HEAD_SIZE_C + i];

        for (int t=(int)CHUNK_C-1; t>=0; t--) {
            uint base = ((bidx*T_C+(uint)c*CHUNK_C+(uint)t)*H_C+hi)*HEAD_SIZE_C;

            r_sh[i]=r[base+i]; w_sh[i]=w[base+i]; k_sh[i]=k[base+i];
            v_sh[i]=v[base+i]; a_sh[i]=a[base+i]; b_sh[i]=b[base+i];
            dy_sh[i]=d_out[base+i]; sa_sh[i]=sa_fwd[base+i];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float ri=r_sh[i], wi=w_sh[i], ki=k_sh[i];
            float ai=a_sh[i], bb=b_sh[i], dyi=dy_sh[i];

            // dr[i] = sum_j h[j][i]*dy[j] -- состояние ДО реконструкции
__DR__
            dr_out[base+i] = dr;

            // Обратная реконструкция: h_prev[j][i] =
            //   (h[j][i] - v[j]*k[i] - sa[j]*b[i]) / w[i]
            float iwi = 1.0f/wi;
            for (uint j=0; j<HEAD_SIZE_C; j++) {
                stT[j]   = (stT[j] - v_sh[j]*ki - sa_sh[j]*bb) * iwi;
                dst[j]  += dyi*r_sh[j];
                dstT[j] += ri*dy_sh[j];
            }

            // ПЯТЬ СКАЛЯРНЫХ ПРОИЗВЕДЕНИЙ ОДНИМ ПРОХОДОМ. Порознь они
            // читали три регистровых массива (stT/dst/dstT) по пять раз;
            // при динамической индексации это верный путь в спилл. Здесь
            // каждый элемент читается один раз, и пять цепочек FMA идут
            // независимо -- ILP вместо развёртки по ACC.
            float dw0=0.0f,dw1=0.0f, dkv0=0.0f,dkv1=0.0f, dvv0=0.0f,dvv1=0.0f;
            float db0=0.0f,db1=0.0f, dsb0=0.0f,dsb1=0.0f;
            for (uint j=0; j<HEAD_SIZE_C; j+=2) {
                float tA=dstT[j],   tB=dstT[j+1];
                float sA=stT[j],    sB=stT[j+1];
                float uA=dst[j],    uB=dst[j+1];
                dw0  += tA*sA;         dw1  += tB*sB;
                dkv0 += tA*v_sh[j];    dkv1 += tB*v_sh[j+1];
                db0  += tA*sa_sh[j];   db1  += tB*sa_sh[j+1];
                dvv0 += uA*k_sh[j];    dvv1 += uB*k_sh[j+1];
                dsb0 += uA*b_sh[j];    dsb1 += uB*b_sh[j+1];
            }
            float dw=dw0+dw1, dkv=dkv0+dkv1, dvv=dvv0+dvv1;
            float db=db0+db1, dsb=dsb0+dsb1;
            dw_out[base+i] = dw;
            dk_out[base+i] = dkv;
            dv_out[base+i] = dvv;
            db_out[base+i] = db;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dsb_sh[i] = dsb;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // ЕДИНСТВЕННАЯ межпотоковая величина: da[i] = sum_j h_prev[j][i]*dSb[j]
__DA__
            da_out[base+i] = da;

            for (uint j=0; j<HEAD_SIZE_C; j++) {
                dst[j]  = dst[j]*w_sh[j] + dsb*a_sh[j];
                dstT[j] = dstT[j]*wi + ai*dsb_sh[j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint j=0; j<HEAD_SIZE_C; j++) dh_in_out[hrow + j] = dst[j];
"""
    for tag, (dst_, ea, eb) in {
        "__DR__":  ("dr",  "stT[{j}]",  "dy_sh[{j}]"),
        "__DA__":  ("da",  "stT[{j}]",  "dsb_sh[{j}]"),
    }.items():
        src = src.replace(tag, _dot4(dst_, ea, eb))

    if w_raw:
        src = _sub1(src, "w_sh[i]=w[base+i];", _W_RAW_LOAD.format(i="i"))
        src = _sub1(src, "dw_out[base+i] = dw;", "dw_out[base+i] = dw * wfac;")
        hdr += _W_HELPERS
    if docs:
        src = _docs_bwd(src, "dst", "hrow", "j")
    kern = mx.fast.metal_kernel(
        name=f"wkv7_ckpt_bwd2_H{H}_T{T}" + ("_wraw" if w_raw else "") + ("_docs" if docs else ""),
        input_names=["r","w","k","v","a","b","h_ckpts","sa_fwd","d_out","d_h_out"]
                    + (["reset"] if docs else []),
        output_names=["dr_out","dw_out","dk_out","dv_out","da_out","db_out","dh_in_out"],
        header=hdr, source=src, atomic_outputs=False,
    )
    _bwd2_cache[key] = kern
    return kern


# ── v3 (29.12.2026): строку/столбец состояния делят P соседних потоков ─────────
# ЧТО МЕНЯЕТСЯ. Схема v2 (транспонированное состояние) сохранена, но столбец i
# теперь держат P соседних потоков одной SIMD-группы: каждый -- 64/P элементов
# stT/dst/dstT вместо 64. Скалярные произведения -- частичная сумма плюс
# simd_shuffle_xor по P линиям (без threadgroup-памяти и барьеров). Прямое
# ядро -- так же по строке h_row.
#
# ПОЧЕМУ. v2 держит на поток три массива по 64 float. Замер (opt2912/wkv_scale.py,
# H=4, T=512): fwd+bwd насыщается уже на 32 группах (B=8) -- время на
# последовательность дальше не падает (1.44 мс/слой против 0.22 у прямого) --
# ядро упирается в регистры, а не в работу. С P=4 (16 float на массив):
# fwd+bwd B16/T512/H4 23.3 -> 10.6 мс, B1/T512/H32 9.8 -> 6.0, B4/T2048/H4 25.3 -> 14.2;
# шаг pretrain 12x256 B16 T512: 932 -> 761 мс, лосс тот же до 5 знака.
# Прямое ядро на насыщенной сетке (B*H >= 64) от разделения не выигрывает
# (P=4 -- даже хуже), на малой -- да (B1/H32 2.5 -> 2.0 мс, B4/T2048/H4 7.3 -> 4.4):
# отсюда правило V3_FWD_P при B*H <= V3_FWD_MAX_TG, иначе прежнее прямое ядро.
#
# ЧИСЛА. Меняется только порядок сложения: расхождение с v2 ~2.5e-7
# относительно максимума, ошибка против эталона (autograd по einsum) та же, что
# у v2 (гейт tests/test_wkv_v3.py).
#
# УМОЛЧАНИЕ ВКЛЮЧЕНО 30.12 решением владельца. Проверено: гейт tests/test_wkv_v3.py (с
# мутациями), A/B pretrain 12x256 (3 сида, 1500 шагов): v3 - v2 = +0.000 [-0.001; +0.002];
# шаг pretrain 0.83-0.92 от прежнего на шести формах (opt2912/speed_matrix.py).
# Прежние ядра: WKV_V3=0 или ck.V3 = False (флаг читается на каждый вызов -- A/B в одном процессе).
V3 = os.environ.get("WKV_V3", "1") != "0"
V3_BWD_P = 4
V3_FWD_P = 2
V3_FWD_MAX_TG = 32
_bwd3_cache: dict = {}
_fwd3_cache: dict = {}


def _xor_reduce(x, P):
    """x += simd_shuffle_xor(x, o) по o = P/2 .. 1: после -- сумма P линий у каждой."""
    return "".join(f"\n            {x} += simd_shuffle_xor({x}, {o}u);"
                   for o in [P >> s for s in range(1, P.bit_length())])


def _hdr_v3(H, T, P):
    return f"""
constant uint HEAD_SIZE_C = {HEAD_SIZE};
constant uint T_C         = {T};
constant uint CHUNK_C     = {CHUNK};
constant uint N_CHUNKS_C  = {T // CHUNK};
constant uint H_C         = {H};
constant uint P_C         = {P};
constant uint JN_C        = {HEAD_SIZE // P};
"""


def _get_ckpt_fwd_v3(H: int, T: int, P: int, w_raw: bool = False, docs: bool = False):
    key = (H, T, P, w_raw, docs)
    if key in _fwd3_cache: return _fwd3_cache[key]
    assert P in (2, 4, 8, 16), P
    red = lambda x: _xor_reduce(x, P)
    wl = "w_sh[dv]=wkv_decay((float)w[base+dv]);" if w_raw else "w_sh[dv]=w[base+dv];"
    reset = ("""
        if (c > 0 && reset[bi*N_CHUNKS_C + c] != 0)
            for (uint jj=0; jj<JN_C; jj++) h_row[jj] = h_in[hb+jj];""" if docs else "")
    src = r"""
    // поток tid: строка dv = tid / P_C, её часть j0..j0+JN_C-1 (q = tid % P_C)
    uint tid = thread_position_in_threadgroup.x;
    uint dv  = tid / P_C, q = tid % P_C;
    uint j0  = q * JN_C;
    uint bhi = threadgroup_position_in_grid.x;
    uint bi  = bhi / H_C, hi = bhi % H_C;
    threadgroup float a_sh[HEAD_SIZE_C], w_sh[HEAD_SIZE_C], k_sh[HEAD_SIZE_C];
    threadgroup float b_sh[HEAD_SIZE_C], r_sh[HEAD_SIZE_C];
    float h_row[JN_C];
    uint hb = (bi*H_C+hi)*HEAD_SIZE_C*HEAD_SIZE_C + dv*HEAD_SIZE_C + j0;
    for (uint jj=0; jj<JN_C; jj++) h_row[jj] = h_in[hb+jj];
    for (uint c=0; c<N_CHUNKS_C; c++) {__RESET__
        for (uint t=0; t<CHUNK_C; t++) {
            uint base = ((bi*T_C + c*CHUNK_C + t)*H_C + hi)*HEAD_SIZE_C;
            if (q == 0) {
                a_sh[dv]=a[base+dv]; __WL__ k_sh[dv]=k[base+dv];
                b_sh[dv]=b[base+dv]; r_sh[dv]=r[base+dv];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float s0=0.0f, s1=0.0f;
            for (uint jj=0; jj<JN_C; jj+=2) {
                s0 += h_row[jj]*a_sh[j0+jj]; s1 += h_row[jj+1]*a_sh[j0+jj+1];
            }
            float sa = s0 + s1;__REDSA__
            float vv = v[base+dv];
            for (uint jj=0; jj<JN_C; jj++)
                h_row[jj] = w_sh[j0+jj]*h_row[jj] + vv*k_sh[j0+jj] + sa*b_sh[j0+jj];
            float y0=0.0f, y1=0.0f;
            for (uint jj=0; jj<JN_C; jj+=2) {
                y0 += h_row[jj]*r_sh[j0+jj]; y1 += h_row[jj+1]*r_sh[j0+jj+1];
            }
            float y = y0 + y1;__REDY__
            if (q == 0) { sa_out[base+dv] = sa; out[base+dv] = y; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint ckb = ((bi*H_C+hi)*N_CHUNKS_C + c)*HEAD_SIZE_C*HEAD_SIZE_C + dv*HEAD_SIZE_C + j0;
        for (uint jj=0; jj<JN_C; jj++) h_checkpoints[ckb+jj] = h_row[jj];
    }
    for (uint jj=0; jj<JN_C; jj++) h_out[hb+jj] = h_row[jj];
"""
    src = (src.replace("__RESET__", reset).replace("__WL__", wl)
              .replace("__REDSA__", red("sa")).replace("__REDY__", red("y")))
    hdr = _hdr_v3(H, T, P) + (_W_HELPERS if w_raw else "")
    kern = mx.fast.metal_kernel(
        name=f"wkv7_ckpt_fwd3_H{H}_T{T}_P{P}" + ("_wraw" if w_raw else "") + ("_docs" if docs else ""),
        input_names=["r","w","k","v","a","b","h_in"] + (["reset"] if docs else []),
        output_names=["out","h_out","sa_out","h_checkpoints"],
        header=hdr, source=src,
    )
    _fwd3_cache[key] = kern
    return kern


def _docs_bwd_v3():
    """Граница документа в обратном ядре v3: градиент по состоянию в начале куска -> dh_in
    (+=, выход обнулён init_value), дальше влево -- ноль (обе копии, dst и dstT)."""
    return """
        if (c > 0 && reset[bidx*N_CHUNKS_C + (uint)c] != 0) {
            for (uint jj=0; jj<JN_C; jj++) {
                dh_in_out[hrow + j0 + jj] += dst[jj]; dst[jj] = 0.0f; dstT[jj] = 0.0f;
            }
        }"""


# множитель цепного правила d w / d raw = -0.606531 * w * s * (1 - s) -- тот же, что в
# _W_RAW_LOAD у v2; здесь из w_sh / wraw_sh, которые пишет линия q == 0
_V3_DW_FACTOR = "(-0.606531f * w_sh[i] * (wkv_sig(wraw_sh[i]) * (1.0f - wkv_sig(wraw_sh[i]))))"


_GOUT = {mx.float32: "float", mx.bfloat16: "bfloat16_t", mx.float16: "half"}


def _get_ckpt_bwd_v3(H: int, T: int, P: int, w_raw: bool = False, docs: bool = False,
                     gdtype=mx.float32):
    """gdtype -- тип выходов dr..db (NATIVE_GRADS); dh_in всегда fp32."""
    gt = _GOUT[gdtype]
    key = (H, T, P, w_raw, docs, gt)
    if key in _bwd3_cache: return _bwd3_cache[key]
    assert P in (2, 4, 8, 16), P
    red = lambda x: _xor_reduce(x, P)

    def dot(dst, ea, eb):
        return (f"            float {dst};\n"
                f"            {{ float _a0=0.0f, _a1=0.0f;\n"
                f"              for (uint jj=0; jj<JN_C; jj+=2) {{\n"
                f"                  _a0 += {ea.format(jj='jj')}*{eb.format(j='j0+jj')};\n"
                f"                  _a1 += {ea.format(jj='jj+1')}*{eb.format(j='j0+jj+1')}; }}\n"
                f"              {dst} = _a0 + _a1; }}" + red(dst))

    # сырое затухание: w и множитель цепного правила -- как в v2 (_W_RAW_LOAD), но
    # w_sh пишет линия q == 0, а wfac нужен ей же при записи dw
    wl = ("wraw_sh[i] = (float)w[base+i]; w_sh[i] = wkv_decay(wraw_sh[i]);" if w_raw
          else "w_sh[i]=w[base+i];")
    dw = f"dw * {_V3_DW_FACTOR}" if w_raw else "dw"
    reset = _docs_bwd_v3() if docs else ""
    fin = "+=" if docs else "="
    src = r"""
    // поток tid: столбец i = tid / P_C, его часть j0..j0+JN_C-1 (q = tid % P_C)
    uint tid  = thread_position_in_threadgroup.x;
    uint i    = tid / P_C, q = tid % P_C;
    uint j0   = q * JN_C;
    uint bhi  = threadgroup_position_in_grid.x;
    uint bidx = bhi / H_C, hi = bhi % H_C;

    threadgroup float r_sh[HEAD_SIZE_C], w_sh[HEAD_SIZE_C], k_sh[HEAD_SIZE_C];
    threadgroup float v_sh[HEAD_SIZE_C], a_sh[HEAD_SIZE_C], b_sh[HEAD_SIZE_C];
    threadgroup float dy_sh[HEAD_SIZE_C], sa_sh[HEAD_SIZE_C], dsb_sh[HEAD_SIZE_C];
    threadgroup float wraw_sh[HEAD_SIZE_C];

    // stT[jj] = h[j0+jj][i], dst[jj] = dS[i][j0+jj], dstT[jj] = dS[j0+jj][i]
    float stT[JN_C], dst[JN_C], dstT[JN_C];
    uint hbase = (bidx*H_C+hi)*HEAD_SIZE_C*HEAD_SIZE_C;
    uint hrow  = hbase + i*HEAD_SIZE_C;
    for (uint jj=0; jj<JN_C; jj++) {
        dst[jj]  = d_h_out[hrow + j0 + jj];
        dstT[jj] = d_h_out[hbase + (j0+jj)*HEAD_SIZE_C + i];
    }
    for (int c=(int)N_CHUNKS_C-1; c>=0; c--) {
        uint ckb = ((bidx*H_C+hi)*N_CHUNKS_C+(uint)c)*HEAD_SIZE_C*HEAD_SIZE_C;
        for (uint jj=0; jj<JN_C; jj++) stT[jj] = h_ckpts[ckb + (j0+jj)*HEAD_SIZE_C + i];
        for (int t=(int)CHUNK_C-1; t>=0; t--) {
            uint base = ((bidx*T_C+(uint)c*CHUNK_C+(uint)t)*H_C+hi)*HEAD_SIZE_C;
            if (q == 0) {
                r_sh[i]=r[base+i]; __WL__ k_sh[i]=k[base+i];
                v_sh[i]=v[base+i]; a_sh[i]=a[base+i]; b_sh[i]=b[base+i];
                dy_sh[i]=d_out[base+i]; sa_sh[i]=sa_fwd[base+i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // скаляры столбца (r_sh[i], w_sh[i], ...) читаются из общей памяти в месте использования,
            // без копий в регистры: регистров у ядра впритык (96, сброс 192 байта), копии стоили 3.7 %
            // (31.12, gpudebug + wkv-замер; побитно то же)

            // dr[i] = sum_j h[j][i]*dy[j] -- состояние ДО реконструкции
__DR__
            if (q == 0) dr_out[base+i] = (wkv_gout_t)dr;

            float iwi = 1.0f/w_sh[i];
            for (uint jj=0; jj<JN_C; jj++) {
                uint j = j0 + jj;
                stT[jj]   = (stT[jj] - v_sh[j]*k_sh[i] - sa_sh[j]*b_sh[i]) * iwi;
                dst[jj]  += dy_sh[i]*r_sh[j];
                dstT[jj] += r_sh[i]*dy_sh[j];
            }
            float dw0=0.0f,dw1=0.0f, dkv0=0.0f,dkv1=0.0f, dvv0=0.0f,dvv1=0.0f;
            float db0=0.0f,db1=0.0f, dsb0=0.0f,dsb1=0.0f;
            for (uint jj=0; jj<JN_C; jj+=2) {
                uint j = j0 + jj;
                float tA=dstT[jj], tB=dstT[jj+1], sA=stT[jj], sB=stT[jj+1];
                float uA=dst[jj],  uB=dst[jj+1];
                dw0  += tA*sA;         dw1  += tB*sB;
                dkv0 += tA*v_sh[j];    dkv1 += tB*v_sh[j+1];
                db0  += tA*sa_sh[j];   db1  += tB*sa_sh[j+1];
                dvv0 += uA*k_sh[j];    dvv1 += uB*k_sh[j+1];
                dsb0 += uA*b_sh[j];    dsb1 += uB*b_sh[j+1];
            }
            float dw=dw0+dw1, dkv=dkv0+dkv1, dvv=dvv0+dvv1, db=db0+db1, dsb=dsb0+dsb1;__RED5__
            if (q == 0) {
                dw_out[base+i] = (wkv_gout_t)(__DW__);
                dk_out[base+i] = (wkv_gout_t)dkv; dv_out[base+i] = (wkv_gout_t)dvv; db_out[base+i] = (wkv_gout_t)db;
            }
            // барьер ПЕРЕД записью dsb_sh не нужен: прошлый шаг дочитал dsb_sh до своего последнего барьера
            if (q == 0) dsb_sh[i] = dsb;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // da[i] = sum_j h_prev[j][i]*dSb[j]
__DA__
            if (q == 0) da_out[base+i] = (wkv_gout_t)da;

            for (uint jj=0; jj<JN_C; jj++) {
                uint j = j0 + jj;
                dst[jj]  = dst[jj]*w_sh[j] + dsb*a_sh[j];
                dstT[jj] = dstT[jj]*w_sh[i] + a_sh[i]*dsb_sh[j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }__RESET__
    }
    for (uint jj=0; jj<JN_C; jj++) dh_in_out[hrow + j0 + jj] __FIN__ dst[jj];
"""
    src = (src.replace("__WL__", wl).replace("__DW__", dw).replace("__RESET__", reset)
              .replace("__FIN__", fin)
              .replace("__DR__", dot("dr", "stT[{jj}]", "dy_sh[{j}]"))
              .replace("__DA__", dot("da", "stT[{jj}]", "dsb_sh[{j}]"))
              .replace("__RED5__", "".join(red(x) for x in ("dw", "dkv", "dvv", "db", "dsb"))))
    hdr = _hdr_v3(H, T, P) + f"typedef {gt} wkv_gout_t;\n" + (_W_HELPERS if w_raw else "")
    kern = mx.fast.metal_kernel(
        name=f"wkv7_ckpt_bwd3_H{H}_T{T}_P{P}" + ("_wraw" if w_raw else "") + ("_docs" if docs else "")
             + ("" if gt == "float" else f"_g{gt}"),
        input_names=["r","w","k","v","a","b","h_ckpts","sa_fwd","d_out","d_h_out"]
                    + (["reset"] if docs else []),
        output_names=["dr_out","dw_out","dk_out","dv_out","da_out","db_out","dh_in_out"],
        header=hdr, source=src, atomic_outputs=False,
    )
    _bwd3_cache[key] = kern
    return kern


def make_wkv7_checkpoint_with_state(B: int, T: int, H: int, D: int = HEAD_SIZE,
                                    w_raw: bool = False, docs: bool = False):
    """
    Create a stateful checkpoint-kernel function.

    The returned callable accepts ``(r, w, k, v, a, b, h_in)`` and returns
    ``(out, h_out)``. Exposing the boundary state makes the full VJP, including
    ``d_h_in``, available for correctness tests and state-tuning use cases.

    docs=True: callable takes ``(r, w, k, v, a, b, h_in, reset)``, reset [B, T/16]
    int -- кусок начинает новый документ (состояние заново из h_in).
    """
    assert T % CHUNK == 0, f"T={T} должно делиться на CHUNK={CHUNK}"
    N = T // CHUNK

    def run_fwd(r, w, k, v, a, b, h_in, extra):
        if V3 and B * H <= V3_FWD_MAX_TG:      # малая сетка -- строку делят V3_FWD_P потоков
            kern = _get_ckpt_fwd_v3(H, T, V3_FWD_P, w_raw, docs)
            grid, tg = (B*H*D*V3_FWD_P, 1, 1), (D*V3_FWD_P, 1, 1)
        else:
            kern = _get_ckpt_fwd(H, T, w_raw, docs)
            grid, tg = (B*H, D, 1), (1, D, 1)
        res = kern(
            inputs=_ins([r, w, k, v, a, b], NATIVE_INPUTS) + [h_in.astype(mx.float32)] + extra,
            grid=grid, threadgroup=tg,
            output_shapes=[(B,T,H,D), (B,H,D,D), (B,T,H,D), (B,H,N,D,D)],
            output_dtypes=[mx.float32]*4,
        )
        return res[0], res[1], res[2], res[3]

    def run_bwd(primals, cotangents, outputs, extra):
        r, w, k, v, a, b, h_in = primals[:7]
        d_out, d_h_out, _, _ = cotangents
        _, _, sa_fwd, h_ckpts = outputs
        # mx.eval убран — Metal kernel принимает lazy tensors,
        # mx.compile запрещает eval внутри трансформаций
        gdt = [mx.float32] * 6
        if V3:
            # типы приматов r..b одинаковые (тип модели); иначе -- fp32, как раньше
            pd = primals[0].dtype
            if NATIVE_GRADS and pd in _GOUT and all(p.dtype == pd for p in primals[:6]):
                gdt = [pd] * 6
            _bwd = _get_ckpt_bwd_v3(H, T, V3_BWD_P, w_raw, docs, gdt[0])
            grid, tg = (B*H*D*V3_BWD_P, 1, 1), (D*V3_BWD_P, 1, 1)
        else:
            _bwd = (_get_ckpt_bwd_v2(H, T, w_raw, docs) if BWD_V2
                    else _get_ckpt_bwd(H, T, w_raw, docs))
            grid, tg = (B*H*D, 1, 1), (D, 1, 1)
        res = _bwd(
            inputs=(_ins([r, w, k, v, a, b], NATIVE_INPUTS)
                    + [x.astype(mx.float32) for x in [h_ckpts, sa_fwd, d_out, d_h_out]] + extra),
            grid=grid, threadgroup=tg,
            output_shapes=[(B,T,H,D)]*6 + [(B,H,D,D)],
            output_dtypes=gdt + [mx.float32],
            init_value=0.0 if docs else None,   # docs: dh_in копится (+=)
        )
        # Приводим градиенты к dtype примала — нужно для bf16/fp16 моделей
        return [g.astype(p.dtype) for g, p in zip(res, primals[:7])]

    if not docs:
        @mx.custom_function
        def _fwd(r, w, k, v, a, b, h_in):
            return run_fwd(r, w, k, v, a, b, h_in, [])

        @_fwd.vjp
        def _vjp(primals, cotangents, outputs):
            return run_bwd(primals, cotangents, outputs, [])

        def wkv7_train_with_state(r, w, k, v, a, b, h_in):
            out, h_out, _, _ = _fwd(r, w, k, v, a, b, h_in)
            return out, h_out
    else:
        @mx.custom_function
        def _fwd(r, w, k, v, a, b, h_in, reset):
            return run_fwd(r, w, k, v, a, b, h_in, [reset.astype(mx.int32)])

        @_fwd.vjp
        def _vjp(primals, cotangents, outputs):
            reset = primals[7]
            return (run_bwd(primals, cotangents, outputs, [reset.astype(mx.int32)])
                    + [mx.zeros_like(reset)])

        def wkv7_train_with_state(r, w, k, v, a, b, h_in, reset):
            out, h_out, _, _ = _fwd(r, w, k, v, a, b, h_in, reset)
            return out, h_out

    return wkv7_train_with_state


def make_wkv7_checkpoint(B: int, T: int, H: int, D: int = HEAD_SIZE, w_raw: bool = False):
    """
    Создаёт функцию wkv7_train использующую checkpoint-kernel.
    Принимает те же аргументы что wkv7_train из wkv7.py.
    """
    wkv7_train_with_state = make_wkv7_checkpoint_with_state(B, T, H, D, w_raw)
    h0 = mx.zeros((B, H, D, D))

    def wkv7_train(r, w, k, v, a, b):
        """Drop-in замена для wkv7_train из wkv7.py"""
        out, _ = wkv7_train_with_state(r, w, k, v, a, b, h0)
        return out

    return wkv7_train
