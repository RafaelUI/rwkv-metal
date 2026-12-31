"""Обратный проход ПО БЛОКАМ: градиент адаптеров при памяти одного блока.

Зачем. Блочный чекпоинт (`grad_checkpoint`) держит между проходами только
входы блоков, но весь обратный проход остаётся ОДНИМ ленивым графом MLX, и
порядок его вычисления выбирает обход графа, а не мы: пересчитанные
активации нескольких блоков оказываются живыми сразу. Замерено на 1.5B
(QLoRA, sym-база, батч 1, ранг 16): пик MLX растёт на ~1.9 ГБ на каждые 1024
токена при ~0.2 ГБ входов блоков -- T=2048 пикует 5.4 ГБ, T=4096 в 16 ГБ не
входит.

Здесь очередь задана явно. Прямой проход без градиента сохраняет вход
каждого блока; затем ln_out, голова и лосс (кусками по `loss_chunk` позиций,
каждый -- свой vjp и eval), затем блоки сверху вниз, и после каждого блока
граф ВЫЧИСЛЯЕТСЯ (eval вне трассировки), так что живёт один блок. Математика
та же, что у автограда по всему графу: цепное правило по блокам, котангент
по v_first копится со всех слоёв и уходит в слой 0, где v_first рождается.
Без кусков градиент ПОБИТНО равен `nn.value_and_grad` (тот же счёт в том же
порядке); с кусками меняется порядок сложения в голове.

Цена по времени та же, что у блочного чекпоинта: каждый блок считается
дважды. Порт SwiftRWKV/Sources/RWKVGen/Training/SequentialBackward.swift.

MLX 0.32.5 исправил порядок пересчёта `mx.checkpoint` (ml-explore/mlx #4907):
пересчёт теперь ждёт котангенты. Перемерено на World 0.1B, LoRA r16 на всех
слоях, батч 1, кэш 1.5e9, footprint по `time -l`: блочный чекпоинт растёт на
+0.94 ГБ на 1024 токена (было +1.19), этот путь -- на +0.45 ГБ при той же
скорости; T=2048: 3.24 против 2.23 ГБ. Путь по блокам остаётся по умолчанию
(experiments/bench_lora_ckpt_vs_seq.py).
"""
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from ..model import rwkv7_x070 as _x070
from ..model import weight_stream as _ws

# Счётчик вызовов: градиент побитно равен автограду, и по числам режим не
# виден -- тесты смотрят сюда.
CALLS = 0
# Прямых проходов с записью (forward_trace) -- для тестов кусков по строкам.
TRACES = 0


def supported(model) -> bool:
    """Все обучаемые параметры принадлежат блокам (LoRA / QLoRA), а модель --
    со списком `blocks`. Иначе -- обычный путь."""
    if not hasattr(model, "blocks") or not hasattr(model, "ln_out"):
        return False
    names = [k for k, _ in tree_flatten(model.trainable_parameters())]
    return bool(names) and all(k.startswith("blocks.") for k in names)


# ───────────────────────────────────────────────────────────────────────
#  Общая часть: тело модели. Что стоит НАД телом (ln_out, голова, лосс),
#  решает вызывающий: языковая модель (value_and_grad ниже) или эмбеддер
#  (rwkv_metal/embedding/sequential.py). Имена градиентов -- относительно
#  модели-тела: `blocks.N.…`, `ln0.…`, `emb.…`.
# ───────────────────────────────────────────────────────────────────────

def layer_keys(model):
    """Плоские имена обучаемых параметров по блокам."""
    return [[k for k, _ in tree_flatten(b.trainable_parameters())] for b in model.blocks]


def stem_keys(model):
    """Обучаемые параметры основания под блоками: [(имя модуля, [имена])]."""
    out = []
    for name in ("emb", "ln0"):
        ks = [k for k, _ in tree_flatten(getattr(model, name).trainable_parameters())]
        if ks:
            out.append((name, ks))
    return out


def first_layer(model):
    """Нижний блок, через который идёт градиент; None -- тело не обучается."""
    if stem_keys(model):
        return 0
    with_params = [l for l, ks in enumerate(layer_keys(model)) if ks]
    return with_params[0] if with_params else None


def _add(grads: dict, name: str, gk: mx.array) -> mx.array:
    """Градиент пачки прибавляется к уже накопленному (первый -- кладётся как есть)."""
    if name in grads:
        gk = grads[name] + gk
    grads[name] = gk
    return gk


def forward_trace(model, x: mx.array, first: Optional[int], stride: int = 1, block_kw=None):
    """Прямой проход без градиента. Возвращает (выход последнего блока -- до
    ln_out, входы блоков начиная с `first`, v_first).

    `stride > 1` -- запись с шагом: хранится вход только каждого `stride`-го
    блока, считая от `first`; остальные `backward_blocks` пересчитывает по
    отрезкам от ближайшего записанного. Память записи делится на `stride`,
    цена -- до одного лишнего прямого прохода. Градиент побитно тот же.
    Порт SwiftRWKV: SequentialBody.forward(stride:)."""
    blocks = model.blocks
    if first is None:
        first = len(blocks)
    stride = max(1, int(stride))
    global TRACES
    TRACES += 1
    h = model.ln0(model.emb(x))
    if _ws.streaming(model):                  # подкачка весов: таблица -- после основания
        mx.eval(h)
        _ws.release_stem(model)
    block_input = {}
    v_first = None
    kw = block_kw or {}
    for l, blk in enumerate(blocks):
        if l >= first and (l - first) % stride == 0:
            block_input[l] = h
        h, v_first = blk(h, v_first, **kw)
        mx.eval(h, v_first)
        _ws.release_layer(model, l)
    return h, block_input, v_first


def _restore_input(model, block_input: dict, l: int, first: int, v_first, block_kw=None):
    """Вход блока `l` при записи с шагом: пересчёт отрезка от ближайшего
    записанного входа ниже. Входы отрезка кладутся в `block_input` -- следующие
    блоки сверху вниз берут их оттуда же."""
    if l in block_input:
        return
    s = max(j for j in block_input if j < l)
    h = block_input[s]
    for j in range(s, l):
        h, _ = model.blocks[j](h, v_first if j > 0 else None, **(block_kw or {}))
        mx.eval(h)
        _ws.release_layer(model, j)
        block_input[j + 1] = h


def backward_blocks(model, block_input: dict, v_first, dx: mx.array, grads: dict,
                    first: Optional[int], x: Optional[mx.array] = None, block_kw=None):
    """Блоки сверху вниз от котангента `dx` на выходе последнего блока.
    Градиенты ПРИБАВЛЯЮТСЯ к `grads` (несколько пачек на один шаг); входы
    блоков освобождаются по ходу. `x` (токены) нужен, только если обучается
    основание -- ln0 / emb. Записанные с шагом входы (`forward_trace(stride=)`)
    восстанавливаются здесь же."""
    if first is None:
        return
    blocks = model.blocks
    L = len(blocks)
    keys = layer_keys(model)
    stem = stem_keys(model)
    stem_needed = bool(stem)
    dv = None                      # накопленный котангент по v_first
    for l in range(L - 1, first - 1, -1):
        blk = blocks[l]
        ks = keys[l]
        current = dict(tree_flatten(blk.trainable_parameters()))
        values = [current[k] for k in ks]
        _restore_input(model, block_input, l, first, v_first, block_kw)
        xin = block_input[l]
        has_v = l > 0
        # У нижнего обучаемого блока котангенты по входу никому не нужны: ниже
        # него нет параметров. Вход тогда -- константа замыкания.
        need_input = l > first or stem_needed
        primals = []
        if need_input:
            primals.append(xin)
            if has_v:
                primals.append(v_first)
        n_data = len(primals)
        primals += values
        outputs_v = not has_v      # слой 0 сам рождает v_first

        kw = block_kw or {}

        def f(*ins, blk=blk, ks=ks, xin=xin, has_v=has_v, need_input=need_input,
              n_data=n_data, outputs_v=outputs_v):
            if ks:
                blk.update(tree_unflatten(list(zip(ks, ins[n_data:]))))
            xi = ins[0] if need_input else xin
            vi = (ins[1] if need_input else v_first) if has_v else None
            xo, vo = blk(xi, vi, **kw)
            return [xo, vo] if outputs_v else [xo]

        cotangents = [dx]
        if outputs_v:
            cotangents.append(dv if dv is not None else mx.zeros_like(v_first))
        g = mx.vjp(f, primals, cotangents)[1]
        if ks:                     # в модели -- значения, а не трассеры
            blk.update(tree_unflatten(list(zip(ks, values))))
        ready = []
        if need_input:
            dx = g[0]
            ready.append(dx)
            if has_v:
                dv = g[1] if dv is None else dv + g[1]
                ready.append(dv)
        for k, gk in zip(ks, g[n_data:]):
            ready.append(_add(grads, f"blocks.{l}.{k}", gk))
        mx.eval(ready)
        _ws.release_layer(model, l)
        del block_input[l]

    if stem_needed:
        assert x is not None, "обучается основание: нужны токены пачки"
        mods = [(getattr(model, name), name, ks) for name, ks in stem]
        values = [dict(tree_flatten(m.trainable_parameters()))[k] for m, _, ks in mods for k in ks]

        def put(ins):
            at = 0
            for m, _, ks in mods:
                m.update(tree_unflatten(list(zip(ks, ins[at:at + len(ks)]))))
                at += len(ks)

        def f0(*ins):
            put(ins)
            return [model.ln0(model.emb(x))]

        g = mx.vjp(f0, values, [dx])[1]
        put(values)
        ready = []
        names = [f"{name}.{k}" for _, name, ks in mods for k in ks]
        for name, gk in zip(names, g):
            ready.append(_add(grads, name, gk))
        mx.eval(ready)
        _ws.release_stem(model)


def loss_piece_positions(loss_chunk: Optional[int], batch: int, length: int) -> int:
    """Сколько позиций по длине в одном куске головы. `loss_chunk` -- бюджет
    позиций на ВЕСЬ батч: кусок логитов -- [B · позиции, V] в fp32, и пока кусок
    считался на строку, пик шага при батче держала голова (SwiftRWKV, 0.1B,
    8 × 512: 3.06 ГБ при куске 256 на строку против 2.04 ГБ при 32). Батч 1 --
    как раньше. Порт SwiftRWKV: LoRAFinetune.lossPieceTokens."""
    if not loss_chunk or loss_chunk <= 0:
        return length
    return max(1, loss_chunk // max(1, batch))


def _head_backward(model, h, y, loss_chunk, weights):
    """ln_out, голова и лосс по кускам позиций: (лосс, котангент на выходе последнего блока)."""
    B, T = y.shape
    hn = model.ln_out(h)
    mx.eval(hn)
    if weights is None:
        scale = mx.array(1.0 / (B * T), dtype=mx.float32)
    else:
        wts = weights.astype(mx.float32)
        scale = 1.0 / mx.maximum(mx.abs(wts).sum(), 1e-9)
    step = loss_piece_positions(loss_chunk, B, T)
    total = mx.array(0.0, dtype=mx.float32)
    pieces = []
    for lo in range(0, T, step):
        hi = min(lo + step, T)
        targets = y[:, lo:hi].reshape(-1)

        wpiece = None if weights is None else wts[:, lo:hi].reshape(-1)

        def piece(hc, targets=targets, wpiece=wpiece):
            logits = _x070.dense(model.head, hc)
            V = logits.shape[-1]
            if wpiece is None:
                # сумма -- в fp32 (30.12): reduction="sum" в типе логитов складывал CE в bf16
                # и округлял ЗНАЧЕНИЕ лосса; градиент от этого не зависит
                return nn.losses.cross_entropy(logits.reshape(-1, V), targets,
                                               reduction="none").astype(mx.float32).sum()
            ce = nn.losses.cross_entropy(logits.reshape(-1, V), targets,
                                         reduction="none").astype(mx.float32)
            return _x070.weighted_token_loss(ce, wpiece)[0]

        value, g = mx.vjp(piece, [hn[:, lo:hi]], [scale])
        mx.eval(value[0], g[0])
        total = total + value[0]
        pieces.append(g[0])
    dh = pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=1)
    dx = mx.vjp(lambda a: model.ln_out(a), [h], [dh])[1][0]
    loss = total * scale
    mx.eval(dx, loss)
    _ws.release_head(model)
    del pieces, hn

    return loss, dx


def value_and_grad(model, x: mx.array, y: mx.array, loss_chunk: Optional[int] = 256,
                   trace_stride: int = 1, weights: Optional[mx.array] = None,
                   mask: Optional[mx.array] = None, doc_start: Optional[mx.array] = None):
    """(лосс, дерево градиентов) -- как `nn.value_and_grad(model, loss)(model, x, y)`
    для `model.loss`, обратным проходом по блокам. `loss_chunk` -- позиций
    головы на весь батч за раз (`loss_piece_positions`); `trace_stride` -- запись
    входов блоков с шагом (`forward_trace`).

    weights [B, T] -- вес лосса на токен (как `RWKV7X070.loss`): лосс --
    sum(w * ce) / sum(w). mask / doc_start -- упаковка документов (`body`).
    Без них путь побитно прежний."""
    getattr(model, "_need_head", lambda: None)()   # голова ЯМ нужна (файл без неё -- отказ)
    global CALLS
    CALLS += 1
    blocks = model.blocks
    L = len(blocks)
    B, T = x.shape

    # обучаемые параметры по блокам: плоские имена и значения
    keys = [[k for k, _ in tree_flatten(b.trainable_parameters())] for b in blocks]
    with_params = [l for l in range(L) if keys[l]]
    assert with_params, "нет обучаемых параметров в блоках"
    first = with_params[0]

    # ── 1. прямой проход без градиента: входы обучаемых блоков ──
    block_kw = {}
    if mask is not None:
        block_kw["mask"] = mask
    if doc_start is not None:
        block_kw["doc_start"] = doc_start
    h, block_input, v_first = forward_trace(model, x, first, trace_stride, block_kw)

    # ── 2. ln_out, голова и лосс: по кускам ──
    loss, dx = _head_backward(model, h, y, loss_chunk, weights)

    # ── 3. блоки сверху вниз ──
    grads = {}
    backward_blocks(model, block_input, v_first, dx, grads, first, block_kw=block_kw)
    return loss, tree_unflatten(list(grads.items()))


# ─────────────────────────────────────────────────────────────────────────────
# Куски по T с передачей состояния (12.12)
#
# Путь выше держит на обратном проходе активации ОДНОГО блока, но на всю длину T:
# у 1.5B QLoRA пик растёт с T (3.9 ГБ при T512, 4.2 ГБ при T2048 и дальше). Здесь
# каждый блок проходит T кусками по `t_chunk`: прямой проход запоминает вход блока
# (вся длина) и состояние на входе каждого куска -- WKV [B, H, S, S] (fp32) и оба
# сдвига [B, 1, D]; обратный проход идёт по блокам сверху вниз, а внутри блока --
# по кускам справа налево, и котангент по состоянию на входе куска c становится
# котангентом по состоянию на выходе куска c - 1. Живут активации одного куска
# одного блока. Математика та же (цепное правило через состояние); ядро WKV --
# путь с состоянием (`wkv7_train_with_state`, оно отдаёт d_h_in).
# Цена -- тот же двойной счёт блока, что и у пути выше, плюс состояния кусков.
# Идея -- rwkv_lightning_cuda (`--ctx 16384 --chunk 8192`).
# ─────────────────────────────────────────────────────────────────────────────

def value_and_grad_tchunk(model, x: mx.array, y: mx.array, t_chunk: int,
                          loss_chunk: Optional[int] = 256,
                          weights: Optional[mx.array] = None, carry: bool = True):
    """(лосс, градиенты) как у `value_and_grad`, но каждый блок -- кусками по T.

    carry=False -- отрицательный контроль для гейта: куски не передают состояние
    (каждый стартует с нулей / state0), то есть это ДРУГАЯ модель."""
    getattr(model, "_need_head", lambda: None)()   # голова ЯМ нужна (файл без неё -- отказ)
    assert t_chunk > 0
    assert not _ws.streaming(model), "куски по T с подкачкой весов не поддержаны"
    assert not stem_keys(model), "куски по T: основание (emb/ln0) не обучается"
    blocks = model.blocks
    L = len(blocks)
    B, T = x.shape
    keys = layer_keys(model)
    first = first_layer(model)
    assert first is not None, "нет обучаемых параметров в блоках"
    bounds = [(s, min(s + t_chunk, T)) for s in range(0, T, t_chunk)]
    NC = len(bounds)

    # ── 1. прямой проход: входы блоков и состояния на входе кусков ──
    h = model.ln0(model.emb(x))
    mx.eval(h)
    block_input, states_in = {}, {}
    v_first = None
    for l, blk in enumerate(blocks):
        if l >= first:
            block_input[l] = h
        outs, vs, st = [], [], None
        for c, (s, e) in enumerate(bounds):
            if l >= first:
                states_in[(l, c)] = st
            hi, ts, cs = st if st is not None else (None, None, None)
            vf = None if l == 0 else v_first[:, s:e]
            xo, vo, ho, tso, cso = blk(h[:, s:e], vf, h_in=hi, tmix_prev=ts, cmix_prev=cs,
                                       return_state=True)
            mx.eval(xo, vo, ho, tso, cso)
            outs.append(xo)
            vs.append(vo)
            st = (ho, tso, cso) if carry else None
        h = mx.concatenate(outs, axis=1) if NC > 1 else outs[0]
        if l == 0:
            v_first = mx.concatenate(vs, axis=1) if NC > 1 else vs[0]
        mx.eval(h, v_first)
        del outs, vs

    # ── 2. голова и лосс ──
    loss, dx = _head_backward(model, h, y, loss_chunk, weights)
    del h

    # ── 3. блоки сверху вниз, внутри блока -- куски справа налево ──
    grads = {}
    dv_total = None                     # котангент по v_first, копится со слоёв l > 0
    for l in range(L - 1, first - 1, -1):
        blk = blocks[l]
        ks = keys[l]
        current = dict(tree_flatten(blk.trainable_parameters()))
        values = [current[k] for k in ks]
        xin = block_input[l]
        has_v = l > 0
        need_input = l > first
        dx_chunks, dv_chunks = [None] * NC, [None] * NC
        dstate = None
        pg = None                       # градиенты параметров блока, сумма по кускам
        for c in range(NC - 1, -1, -1):
            s, e = bounds[c]
            st = states_in[(l, c)]
            primals = []
            if need_input:
                primals.append(xin[:, s:e])
                if has_v:
                    primals.append(v_first[:, s:e])
            n_data = len(primals)
            n_state = 3 if st is not None else 0
            if n_state:
                primals += list(st)
            primals += values

            def f(*ins, s=s, e=e, n_data=n_data, n_state=n_state):
                if ks:
                    blk.update(tree_unflatten(list(zip(ks, ins[n_data + n_state:]))))
                xi = ins[0] if need_input else xin[:, s:e]
                vi = (ins[1] if need_input else v_first[:, s:e]) if has_v else None
                hi, tsi, csi = ins[n_data:n_data + 3] if n_state else (None, None, None)
                xo, vo, ho, tso, cso = blk(xi, vi, h_in=hi, tmix_prev=tsi, cmix_prev=csi,
                                           return_state=True)
                outs = [xo]
                if not has_v:
                    outs.append(vo)     # слой 0 рождает v_first
                return outs + [ho, tso, cso]

            # форма выходов состояния -- из прогона (дёшево: только для нулевого котангента)
            if dstate is None:
                H, S = blk.tmix.H, blk.tmix.S
                D = xin.shape[-1]
                zero_state = [mx.zeros((B, H, S, S), mx.float32),
                              mx.zeros((B, 1, D), xin.dtype), mx.zeros((B, 1, D), xin.dtype)]
            cot = [dx[:, s:e]]
            if not has_v:
                cot.append(dv_total[:, s:e] if dv_total is not None
                           else mx.zeros_like(v_first[:, s:e]))
            cot += list(dstate) if dstate is not None else zero_state
            g = mx.vjp(f, primals, cot)[1]
            if ks:
                blk.update(tree_unflatten(list(zip(ks, values))))
            i = 0
            ready = []
            if need_input:
                dx_chunks[c] = g[0]; ready.append(g[0]); i = 1
                if has_v:
                    dv_chunks[c] = g[1]; ready.append(g[1]); i = 2
            if n_state:
                dstate = tuple(g[i:i + 3]) if carry else None
                ready += list(g[i:i + 3])
                i += 3
            else:
                dstate = None
            # сумма по кускам -- в fp32, к типу параметра один раз в конце: у bf16-адаптеров
            # каждое сложение в bf16 добавляло бы округление (шаг 2^-8) на кусок
            gk = [a.astype(mx.float32) for a in g[i:]]
            pg = gk if pg is None else [a + b for a, b in zip(pg, gk)]
            mx.eval(ready, pg)
        for k, gsum, v in zip(ks, pg or [], values):
            _add(grads, f"blocks.{l}.{k}", gsum.astype(v.dtype))
        if need_input:
            dx = mx.concatenate(dx_chunks, axis=1) if NC > 1 else dx_chunks[0]
            if has_v:
                dvl = mx.concatenate(dv_chunks, axis=1) if NC > 1 else dv_chunks[0]
                dv_total = dvl if dv_total is None else dv_total + dvl
        mx.eval(dx, dv_total, [grads[f"blocks.{l}.{k}"] for k in ks])
        del block_input[l]
    return loss, tree_unflatten(list(grads.items()))
