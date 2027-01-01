"""
RWKV-7 "Goose" x070 — архитектурно ТОЧНАЯ версия для загрузки официальных весов.

Отличия от model/rwkv7.py (эталонная from-scratch версия) — приведены к официальному
x070 (BlinkDL/RWKV-LM RWKV-v7, сверено с ChatRWKV rwkv_pip RWKV_x070_TMix):
  1. decay w: + w0 (bias w_lora_B) внутри sigmoid
  2. iclr a:  без tanh  → sigmoid(a0 + a_lora_B(a_lora_A(xa)))
  3. gate g:  sigmoid ВНУТРИ, линейно наружу → g_lora_B(sigmoid(g_lora_A(xg)))
  4. ln_x:    GroupNorm по головам (num_groups=H, eps=64e-5), не LayerNorm
  5. порядок: WKV → ln_x(GroupNorm) → +bonus → *g  (а не +bonus → ln_x)
  6. token-shift: нулевой паддинг на t=0 в каждом блоке, БЕЗ межблочного переноса
                  (cmix шифтует свой вход)
  + low-rank ranks вычисляются из D по официальной формуле (можно переопределить).

WKV-ядро (model.wkv7.wkv7) и cmix (squared-relu FFN) совпадают с официальными.
lora.py работает без изменений (tmix.{r,k,v,o}_proj — те же имена).
"""

import math
import os
import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint as _nn_checkpoint
from ..kernel.wkv7 import wkv7, wkv7_step
from ..kernel.wkv7_checkpoint import W_RAW_PAD
from .state import RWKVState, gather_last

# ЭКСПЕРИМЕНТ (10.12), по умолчанию выключен; действует только при W_IN_KERNEL = False
# (с 0.5.0 -- не умолчание): подавать затухание w в ядро WKV в fp32, не округляя к типу модели. w = exp(-0.6065*sigmoid(.)) лежит в [0.545, 1];
# у bf16 шаг около 1 -- 2^-9, у fp16 -- 2^-11, так что медленные каналы
# (1 - w < ~1e-3 / 2.4e-4) округляются ровно в 1.0 и перестают забывать.
# Официальное ядро (и rwkv_lightning_cuda) считает w из сырого значения внутри
# ядра в fp32. Ядра rwkv-metal всё равно приводят входы к fp32.
W_FP32 = os.environ.get("RWKV_W_FP32", "0") != "0"

# УМОЛЧАНИЕ С 0.5.0 (12.12, решение владельца): подавать в ядро WKV СЫРОЕ значение
# затухания (w0 + B(tanh(A(xw))), в типе модели), а w = exp(-e^-0.5*sigmoid(.)) и его
# градиент считать внутри ядра в fp32 (kernel/wkv7_checkpoint.py, w_raw). По числам --
# то же, что W_FP32 (w не округляется к типу модели), но без промежуточных fp32-тензоров
# sigmoid/exp, которые autograd держит на обратный проход. При W_IN_KERNEL флаг
# W_FP32 не читается. Паддинг маски -- сырое W_RAW_PAD (даёт w = 1.0 ровно).
# Почему включено: так считает официальное ядро (и rwkv_lightning, и питоновский
# инференс) -- адаптеры и состояния переносимы между рантаймами. Замер (HANDOFF, 12.12,
# World 0.1B, 3 сида): LoRA, обученная с округлённым w, на fp32-рантайме хуже на 0.002 ната
# (и наоборот); state-tuning с fp32 w лучше на 0.0011 в своих условиях; скорость и память
# те же. Прежнее поведение (w округляется к типу модели): W_IN_KERNEL = False и
# W_FP32 = False, или RWKV_W_IN_KERNEL=0 в окружении. Флаг читается на каждом проходе.
W_IN_KERNEL = os.environ.get("RWKV_W_IN_KERNEL", "1") != "0"


# ─────────────────────────────────────────────────────────────────────────
# ЭКСПЕРИМЕНТ (03.08), по умолчанию ВЫКЛЮЧЕН: приводить выход WKV обратно к
# типу входа блока.
#
# Что течёт. Ядро WKV считает рекуррентность в fp32 — иначе нельзя — и
# ВОЗВРАЩАЕТ fp32. Дальше этот тип едет через ln_x, bonus, o_proj, все
# следующие слои и голову. Веса при этом bf16, поэтому каждый матмул
# поднимает ВЕСЬ вес до fp32. Течь начинается в tmix СЛОЯ 0: вход туда ещё
# bf16, выход уже fp32.
#
# Замерено в порту SwiftRWKV (та же архитектура, тот же MLX), 0.1B, release,
# A/B в одном процессе: декод 15.74 → 5.58 мс/ток (×2.82), перплексия на
# смешанном корпусе 16.8459 → 16.8610 (+0.090%). Для масштаба: пресет
# REDUCTION в rwkv-quant стоит +0.12% и считается там «около нуля».
#
# Почему ФЛАГОМ, а не просто исправлено: включение сдвигает числа во всём
# стеке, и rwkv-metal — источник эталонов паритета для SwiftRWKV. Менять
# источник надо согласованно и с ppl на руках, а не мимоходом.
#
#     import rwkv_metal.model.rwkv7_x070 as m
#     m.CAST_WKV_OUTPUT = True
#
# Флаг читается на КАЖДОМ проходе, поэтому обе ветки сравниваются в одном
# процессе — иначе замер ловил бы разницу прогонов, а не веток.
CAST_WKV_OUTPUT = False

# ─────────────────────────────────────────────────────────────────────────
# ПРИВЕДЕНИЕ ВХОДА ПЛОТНОЙ ПРОЕКЦИИ (23.10), по умолчанию ВЫКЛЮЧЕНО; state_tune
# включает его на время обучения (StateTuneConfig.cast_projection_input).
#
# Та же течь fp32, что выше, но закрытая на стороне матмула, как `_matmul_cast`
# квантованного слоя (rwkvq_linear, 22.08, решение владельца): вход проекции
# приводится к типу ВЕСА, матмул -- в типе веса, выход -- обратно в тип входа.
# Остаточный поток остаётся fp32; вес больше не копируется в fp32 на каждом
# проходе. Касается r/k/v/o, ключа и значения channel-mix и головы -- того же
# набора, что и `castDenseProjectionInput` в SwiftRWKV; LoRA-ветки w/a/v/g и
# обёртки адаптеров (не голый nn.Linear) идут прежним путём.
#
# Замер (SwiftRWKV, тот же счёт; g1j 1.5B bf16, T 320, M4, 23.10): шаг state-tuning
# по блокам 1.767 -> 1.475 с; градиент состояния к счёту целиком в fp32 5.1 % ->
# 5.7 % (приведение выхода WKV: 12.0 %).
CAST_DENSE_INPUT = False

# ─────────────────────────────────────────────────────────────────────────
# ОСТАТОЧНЫЙ ПОТОК В FP32 ПРИ BF16-ВЕТКАХ (30.12), ЭКСПЕРИМЕНТ, по умолчанию ВЫКЛЮЧЕН.
#
# С CAST_WKV_OUTPUT весь поток -- bf16, и сумма x = x + h округляется до 8 бит мантиссы на
# каждом слое. Замер (opt2912, 30.12): на 12x256 это не вредит (-0.002 [-0.003; -0.000]),
# на 24x256 -- вредит (+0.014 [+0.012; +0.016] ната), ошибка градиента к fp32 в худшем слое
# 0.026 -> 0.163. Здесь поток x держится в fp32 (как master-копия суммы), а ВХОДЫ ветвей
# (выходы ln1/ln2/ln_out) приводятся к типу весов: матмулы, WKV-вход и сохранённые активации
# ветвей -- bf16, накопление суммы по глубине -- fp32. Имеет смысл вместе с CAST_WKV_OUTPUT.
# Флаг читается на каждом проходе.
RESID_FP32 = False


def _branch_in(y, ln):
    """Вход ветви из fp32-потока -> тип весов нормировки (только при RESID_FP32)."""
    if RESID_FP32 and y.dtype != ln.weight.dtype:
        return y.astype(ln.weight.dtype)
    return y

# ── Остаток гибрида (01.01), ЭКСПЕРИМЕНТ, по умолчанию выключено (выкл. -- побитно прежнее) ──
# HEAD_FP32: при RESID_FP32 вход головы (выход ln_out) остаётся fp32 -- голова считает от fp32-потока.
#   Не помогло (24x256, 5 сидов: +0.0045 к v3) -- эксперимент.
# LNX_FP32: при CAST_WKV_OUTPUT GroupNorm ln_x считается над fp32-выходом WKV, к типу потока
# приводится уже результат нормировки (а не вход). ЧАСТЬ ГИБРИДА с 01.01 (PretrainConfig.bf16_branches
# ставит его на время прогона): 10 сидов -0.0061 [-0.0137; +0.0014] к v3, ниже на 8/10.
HEAD_FP32 = False
LNX_FP32 = False


def _head_in(y, ln):
    return y if HEAD_FP32 else _branch_in(y, ln)


def dense(layer, x):
    """Плотная проекция; при CAST_DENSE_INPUT и входе не в типе веса -- матмул в типе веса."""
    if CAST_DENSE_INPUT and type(layer) is nn.Linear and x.dtype != layer.weight.dtype:
        y = x.astype(layer.weight.dtype) @ layer.weight.T
        if "bias" in layer:
            y = y + layer.bias
        return y.astype(x.dtype)
    return layer(x)


def l2_norm(x):
    return x / mx.sqrt((x * x).sum(axis=-1, keepdims=True) + 1e-12)


def lora_ranks(D: int) -> dict:
    """Официальная формула x070 для low-rank размерностей."""
    f = lambda c, p: max(32, int(round((c * (D ** p)) / 32) * 32))
    return {"w": f(1.8, 0.5), "a": f(1.8, 0.5), "v": f(1.3, 0.5), "g": f(0.6, 0.8)}


def _token_shift(x, x_prev=None, doc_start=None):
    # prev[t] = x[t-1]; prev[0] = x_prev или 0 (обучение)
    pad = mx.zeros_like(x[:, :1]) if x_prev is None else x_prev
    prev = mx.concatenate([pad, x[:, :-1]], axis=1)
    if doc_start is not None:
        # упаковка: на первом токене документа сдвиг берётся заново (как в t = 0)
        prev = mx.where(doc_start[:, :, None], pad, prev)
    return prev


def weighted_token_loss(ce, w):
    """Взвешенный лосс по токенам: (сумма, нормировщик). w >= 0 -- w * CE; w < 0 --
    мягкий unlikelihood |w| * p(цели) = |w| * exp(-CE) (штраф за вероятность цели,
    как `weight < 0` в rwkv_lightning_cuda). Нормировщик -- sum |w|.
    ce, w -- [N] fp32."""
    w = w.astype(mx.float32)
    term = mx.where(w >= 0, w * ce, -w * mx.exp(-ce))
    return term.sum(), mx.abs(w).sum()


def doc_reset_chunks(doc_start):
    """[B, T] флаги начала документа -> [B, T/16] флаги сброса кусков ядра WKV.
    Документы обязаны начинаться на границе куска (см. pack_documents)."""
    return doc_start[:, ::16].astype(mx.int32)


class RWKV_Tmix_x070(nn.Module):
    def __init__(self, config, layer_id: int, ranks: dict = None):
        super().__init__()
        D = config.n_embd
        H = config.n_head
        S = config.head_size
        self.H, self.S = H, S
        self.layer_id = layer_id
        r = ranks or lora_ranks(D)

        # Token-shift lerp
        self.x_r = mx.zeros((1, 1, D))
        self.x_w = mx.zeros((1, 1, D))
        self.x_k = mx.zeros((1, 1, D))
        self.x_v = mx.zeros((1, 1, D))
        self.x_a = mx.zeros((1, 1, D))
        self.x_g = mx.zeros((1, 1, D))

        # Per-head параметры (хранятся как (H,S); официал (D,) → reshape при конвертации)
        self.k_k = mx.ones((H, S))
        self.k_a = mx.zeros((H, S))
        self.r_k = mx.zeros((H, S))

        # Low-rank: decay (w0 = bias w_lora_B)
        self.w_lora_A = nn.Linear(D, r["w"], bias=False)
        self.w_lora_B = nn.Linear(r["w"], D, bias=True)
        # iclr (a0 = bias a_lora_B), БЕЗ tanh в forward
        self.a_lora_A = nn.Linear(D, r["a"], bias=False)
        self.a_lora_B = nn.Linear(r["a"], D, bias=True)
        # value-residual (слои >0), v0 = bias v_lora_B
        if layer_id > 0:
            self.v_lora_A = nn.Linear(D, r["v"], bias=False)
            self.v_lora_B = nn.Linear(r["v"], D, bias=True)
        # gate: sigmoid внутри, без bias (нет g0)
        self.g_lora_A = nn.Linear(D, r["g"], bias=False)
        self.g_lora_B = nn.Linear(r["g"], D, bias=False)

        # Проекции
        self.r_proj = nn.Linear(D, D, bias=False)
        self.k_proj = nn.Linear(D, D, bias=False)
        self.v_proj = nn.Linear(D, D, bias=False)
        self.o_proj = nn.Linear(D, D, bias=False)

        # GroupNorm по головам (как официальный F.group_norm(num_groups=H, eps=64e-5))
        self.ln_x = nn.GroupNorm(H, D, eps=64e-5, affine=True, pytorch_compatible=True)

    def __call__(self, x, v_first, x_prev=None, h_in=None, mask=None,
                 return_state=False, doc_start=None):
        """mask: [B, T] (1 — реальный токен, 0 — паддинг) либо None.

        Пад-позиции делаются НЕЙТРАЛЬНЫМИ для рекуррентности: w←1, k←0, b←0,
        откуда h_next = 1·h + v·0ᵀ + sa·0ᵀ = h. Это точное решение проблемы
        right-padding'а: состояние строки замирает на её последнем реальном
        токене и не зависит ни от числа пад-токенов, ни от соседей по батчу.
        (Оригинальный EmbeddingRWKV вместо этого паддит слева и мирится с тем,
        что пад-токены всё же проходят через рекуррентность.)

        Выход на пад-позициях остаётся мусорным, но модель каузальна: он может
        попасть только на пад-позиции следующих слоёв, до реальных токенов не
        доходит.
        """
        B, T, D = x.shape
        H, S = self.H, self.S

        xx = _token_shift(x, x_prev, doc_start) - x
        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g

        r = dense(self.r_proj, xr).reshape(B, T, H, S)
        k = dense(self.k_proj, xk).reshape(B, T, H, S)
        v = dense(self.v_proj, xv).reshape(B, T, H, S)

        # gate: sigmoid ВНУТРИ, линейно наружу
        g = self.g_lora_B(mx.sigmoid(self.g_lora_A(xg)))

        # a (iclr): БЕЗ tanh, sigmoid(a0 + B(A(xa)))
        a = mx.sigmoid(self.a_lora_B(self.a_lora_A(xa))).reshape(B, T, H, S)

        # decay: exp(-exp(-0.5) * sigmoid(w0 + B(tanh(A(xw)))))
        w = self.w_lora_B(mx.tanh(self.w_lora_A(xw)))
        w_raw = W_IN_KERNEL
        if not w_raw:
            w = mx.exp(-0.606531 * mx.sigmoid(w.astype(mx.float32)))
            w = w if W_FP32 else w.astype(x.dtype)
        w = w.reshape(B, T, H, S)

        kk = l2_norm(k * self.k_k)
        k = k * (1.0 + (a - 1.0) * self.k_a)

        if self.layer_id == 0:
            v_first = v
        else:
            vv = mx.sigmoid(self.v_lora_B(self.v_lora_A(xv))).reshape(B, T, H, S)
            v = v + (v_first - v) * vv

        # WKV-7: a_kernel = -kk, b_kernel = kk * a
        k_wkv, b_wkv = k, kk * a
        if mask is not None:
            m = mask.reshape(B, T, 1, 1).astype(w.dtype)
            if w_raw:               # сырое W_RAW_PAD -> w = 1.0 внутри ядра
                w = mx.where(m > 0, w, mx.array(W_RAW_PAD, dtype=w.dtype))
            else:
                w = w * m + (1.0 - m)   # w=1 на паддинге → состояние не затухает
            k_wkv = k_wkv * m       # обнуляет v·kᵀ
            b_wkv = b_wkv * m       # обнуляет sa·bᵀ

        if doc_start is not None:
            # упаковка документов: сброс состояния к h_in в начале каждого документа
            out, h_out = wkv7(r, w, k_wkv, v, -kk, b_wkv, training=True, state=h_in,
                              return_state=True, w_raw=w_raw,
                              doc_reset=doc_reset_chunks(doc_start))
        elif T == 1:
            # Checkpoint-ядро требует T кратного 16, то есть один токен стоил
            # бы 16 шагов. Разворачиваем шаг в обычные MLX-операции: та же
            # математика, autograd бесплатно, в 16 раз меньше работы. Это путь
            # реранкера (один токен-зонд поверх состояния) и пошагового
            # инференса.
            if h_in is None:
                h_in = mx.zeros((B, H, S, S), dtype=mx.float32)
            out, h_out = wkv7_step(r, w, k_wkv, v, -kk, b_wkv, h_in, w_raw=w_raw)
        elif return_state or h_in is not None:
            out, h_out = wkv7(r, w, k_wkv, v, -kk, b_wkv, training=True,
                              state=h_in, return_state=True, w_raw=w_raw)
        else:
            out, h_out = wkv7(r, w, k_wkv, v, -kk, b_wkv, training=True, w_raw=w_raw)

        # ЕДИНСТВЕННАЯ точка, где fp32 из ядра входит в остаточный поток.
        # Приводится ВЫХОД, а не рекуррентность: h_out остаётся fp32 всегда,
        # иначе состояние потеряло бы точность и пошаговый путь разошёлся бы
        # со сплошным. См. CAST_WKV_OUTPUT наверху файла.
        if CAST_WKV_OUTPUT and not LNX_FP32:
            out = out.astype(x.dtype)

        # Порядок официала: ln_x (GroupNorm) ДО bonus
        # ln_x per-token: канон RWKV-7 — F.group_norm(x.view(B*T, C), H).
        # reshape(B, T, D) подал бы [B,T,D] в MLX GroupNorm, и та усреднила бы
        # по ВСЕМ T внутри головы (утечка будущего при teacher-forcing).
        out = self.ln_x(out.reshape(B * T, D)).reshape(B, T, H, S)
        if CAST_WKV_OUTPUT and LNX_FP32:
            out = out.astype(x.dtype)
        bonus = (r * k * self.r_k).sum(axis=-1, keepdims=True) * v
        out = (out + bonus).reshape(B, T, D)

        y = dense(self.o_proj, out * g)
        if return_state:
            return y, v_first, h_out
        return y, v_first


class RWKV_CMix_x070(nn.Module):
    def __init__(self, config):
        super().__init__()
        D = config.n_embd
        self.x_k = mx.zeros((1, 1, D))
        self.key = nn.Linear(D, D * 4, bias=False)
        self.value = nn.Linear(D * 4, D, bias=False)

    def __call__(self, x, x_prev=None, doc_start=None):
        xx = _token_shift(x, x_prev, doc_start) - x   # шифтует СВОЙ вход, нулевой паддинг t=0
        xk = x + xx * self.x_k
        return dense(self.value, nn.relu(dense(self.key, xk)) ** 2)


class RWKVBlock(nn.Module):
    def __init__(self, config, layer_id: int, ranks: dict = None):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.tmix = RWKV_Tmix_x070(config, layer_id, ranks)
        self.cmix = RWKV_CMix_x070(config)

    def __call__(self, x, v_first, h_in=None, mask=None, tmix_prev=None,
                 cmix_prev=None, end_idx=None, return_state=False, doc_start=None):
        """Быстрый путь (без состояния) — ровно как раньше: token-shift
        стартует с нуля в каждом блоке, межблочного переноса нет.

        Путь с состоянием возвращает (x, v_first, h_out, tmix_shift, cmix_shift),
        где сдвиги сняты с позиции end_idx (или последней, если end_idx=None) —
        именно они нужны, чтобы продолжение совпало со сплошным проходом.
        """
        # Подключённое начальное состояние (model/initial_state.py): берётся
        # только там, где вызывающий своего не передал. [1, ...] транслируется
        # на батч ЗДЕСЬ, внутри блока, -- vjp блока сам суммирует градиент
        # состояния по строкам. wkv -- всегда fp32, сдвиги -- в типе потока.
        s0 = self.get("state0")
        if s0 is not None:
            B = x.shape[0]
            if h_in is None:
                h_in = mx.broadcast_to(s0.wkv.astype(mx.float32)[None], (B,) + tuple(s0.wkv.shape))
            if tmix_prev is None:
                tmix_prev = mx.broadcast_to(s0.tmix_shift.astype(x.dtype), (B, 1, x.shape[-1]))
            if cmix_prev is None:
                cmix_prev = mx.broadcast_to(s0.cmix_shift.astype(x.dtype), (B, 1, x.shape[-1]))
        x1 = _branch_in(self.ln1(x), self.ln1)
        if return_state:
            h, v_first, h_out = self.tmix(x1, v_first, x_prev=tmix_prev,
                                          h_in=h_in, mask=mask, return_state=True,
                                          doc_start=doc_start)
        else:
            h, v_first = self.tmix(x1, v_first, x_prev=tmix_prev, h_in=h_in,
                                   mask=mask, doc_start=doc_start)
        x = x + h
        x2 = _branch_in(self.ln2(x), self.ln2)
        x = x + self.cmix(x2, x_prev=cmix_prev, doc_start=doc_start)
        if return_state:
            return x, v_first, h_out, gather_last(x1, end_idx), gather_last(x2, end_idx)
        return x, v_first


class RWKV7X070(nn.Module):
    def __init__(self, config, ranks: dict = None):
        super().__init__()
        self.config = config
        self._grad_ckpt = False  # per-block gradient checkpointing (set by finetune)
        self.ranks = ranks or lora_ranks(config.n_embd)
        self.emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.ln0 = nn.LayerNorm(config.n_embd)
        self.blocks = [RWKVBlock(config, i, self.ranks) for i in range(config.n_layer)]
        self.ln_out = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def set_dtype(self, dtype):
        """Convert all parameters to the given dtype ("bfloat16"|"float32"|mx.Dtype).

        Sensitive reductions (loss, WKV recurrence) stay fp32 internally, so
        bf16 is mixed-precision. Note: quantized (QLoRA) layers are unaffected.
        """
        from mlx.utils import tree_map
        if isinstance(dtype, str):
            dtype = {"bfloat16": mx.bfloat16, "bf16": mx.bfloat16,
                     "float32": mx.float32, "fp32": mx.float32}[dtype]
        # Матрица WKV подключённого состояния (blocks.N.state0.wkv) остаётся
        # fp32: рекуррентность считается в fp32, и состояние -- её часть.
        from mlx.utils import tree_flatten, tree_unflatten
        self.update(tree_unflatten([
            (k, v if k.endswith("state0.wkv") else v.astype(dtype))
            for k, v in tree_flatten(self.parameters())
        ]))
        mx.eval(self.parameters())
        return self

    def body(self, idx, state=None, mask=None, end_idx=None, return_state=False,
             doc_start=None):
        """Всё кроме lm-головы; возвращает скрытые состояния [B, T, D].

        state:        RWKVState — продолжить с этого состояния (или None).
        mask:         [B, T] — 1 у реальных токенов, 0 у right-паддинга.
                      Без неё пад-токены попадают в рекуррентность и портят
                      финальное состояние (на сами скрытые состояния реальных
                      позиций они, будучи справа, не влияют никогда).
        end_idx:      [B] — позиция последнего реального токена; нужна только
                      при return_state, чтобы снять token-shift там, а не в
                      конце паддинга.
        return_state: вернуть (h, RWKVState) вместо h.

        doc_start:    [B, T] bool -- упаковка документов в строку (pack_documents):
                      на первом токене документа состояние WKV и оба сдвига
                      начинаются заново (с нулей или подключённого state0).
                      Документы -- на границах кусков по 16, хвосты -- маской.

        Путь с состоянием намеренно не оборачивается в gradient checkpointing:
        он существует ради инференса и обучения НАД замороженной базой, где
        пересчёт активаций ничего не экономит.
        """
        x = self.ln0(self.emb(idx))
        if RESID_FP32:
            x = x.astype(mx.float32)
        v_first = None

        if doc_start is not None and not return_state and state is None:
            for block in self.blocks:
                if self._grad_ckpt:
                    x, v_first = _nn_checkpoint(
                        block, lambda a, b, blk=block: blk(a, b, mask=mask, doc_start=doc_start)
                    )(x, v_first)
                else:
                    x, v_first = block(x, v_first, mask=mask, doc_start=doc_start)
            return _head_in(self.ln_out(x), self.ln_out)

        if not return_state and state is None:
            for block in self.blocks:
                if self._grad_ckpt:
                    x, v_first = _nn_checkpoint(block)(x, v_first)
                else:
                    x, v_first = block(x, v_first)
            return _head_in(self.ln_out(x), self.ln_out)

        wkvs, tshifts, cshifts = [], [], []
        for i, block in enumerate(self.blocks):
            h_in = None if state is None else state.wkv[i]
            tprev = None if state is None else state.tmix_shift[i]
            cprev = None if state is None else state.cmix_shift[i]
            if return_state:
                x, v_first, h_out, ts, cs = block(
                    x, v_first, h_in=h_in, mask=mask, tmix_prev=tprev,
                    cmix_prev=cprev, end_idx=end_idx, return_state=True,
                    doc_start=doc_start)
                wkvs.append(h_out); tshifts.append(ts); cshifts.append(cs)
            else:
                x, v_first = block(x, v_first, h_in=h_in, mask=mask,
                                   tmix_prev=tprev, cmix_prev=cprev, doc_start=doc_start)

        h = _head_in(self.ln_out(x), self.ln_out)
        if return_state:
            return h, RWKVState.stack(wkvs, tshifts, cshifts)
        return h

    def states(self, idx, mask=None, end_idx=None, state=None) -> RWKVState:
        """Только состояние на конце последовательности, без скрытых состояний.

        Это вход реранкера: он читает свёрнутую в state историю пары
        (документ, запрос), а не потокенные активации.
        """
        _, st = self.body(idx, state=state, mask=mask, end_idx=end_idx,
                          return_state=True)
        return st

    # True -- загружено из файла без головы ЯМ (convert.load_pretrained): голова -- нули
    lm_head_missing = False

    def _need_head(self):
        if self.lm_head_missing:
            raise ValueError("у модели нет головы ЯМ (в файле не было head.weight): это векторная "
                             "модель -- берите body() / Embedder, а не логиты")

    def __call__(self, idx, mask=None, doc_start=None):
        self._need_head()
        if mask is None and doc_start is None:
            return dense(self.head, self.body(idx))
        return dense(self.head, self.body(idx, mask=mask, doc_start=doc_start))

    def loss(self, idx, targets, weights=None, mask=None, doc_start=None):
        """Средний CE. weights [B, T] (по выбору) -- вес лосса на токен:
        sum(w * ce) / sum(w) (0 -- токен не учится: паддинг упаковки, промпт);
        отрицательный вес -- мягкий unlikelihood (weighted_token_loss).
        mask/doc_start -- см. body (упаковка документов)."""
        self._need_head()
        if weights is not None or mask is not None or doc_start is not None:
            logits = self(idx, mask=mask, doc_start=doc_start)
            B, T, V = logits.shape
            ce = nn.losses.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T),
                                         reduction="none").astype(mx.float32)
            if weights is None:
                return ce.mean()
            num, den = weighted_token_loss(ce, weights.reshape(B * T))
            return num / mx.maximum(den, 1e-9)
        chunk = getattr(self, "_loss_chunk", None)
        if chunk:
            return self._loss_chunked(idx, targets, int(chunk))
        logits = self(idx)
        B, T, V = logits.shape
        # Среднее -- в fp32. При bf16-логитах (CAST_WKV_OUTPUT) CE по токену -- bf16, и среднее
        # в bf16 округляло ЗНАЧЕНИЕ лосса (14.125 вместо 14.136; лог, val); градиент от этого не
        # зависит (побитно тот же). При fp32-логитах приведение -- тождество.
        return nn.losses.cross_entropy(
            logits.reshape(B * T, V), targets.reshape(B * T)
        ).astype(mx.float32).mean()

    def _loss_chunked(self, idx, targets, chunk: int):
        """Голова и лосс кусками по `chunk` позиций, каждый кусок -- checkpoint.

        Между прямым и обратным проходом живёт только вход головы [B*T, D];
        логиты [chunk, V] пересчитываются в обратном проходе по одному куску.
        Цена -- второй матмул головы. Экономия памяти держится на порядке
        пересчёта checkpoint, исправленном в MLX 0.32.5 (#4907): на 0.31.x
        пересчёты всех кусков могут оказаться живыми сразу.
        Лосс каждой позиции -- fp32 (mx.fast.cross_entropy), сумма -- fp32;
        от пути без кусков отличается только порядком сложения.
        """
        h = self.body(idx)
        B, T, D = h.shape
        N = B * T
        h = h.reshape(N, D)
        t = targets.reshape(N)
        fast_ce = getattr(mx.fast, "cross_entropy", None)

        def piece(hc, tc):
            logits = dense(self.head, hc)
            if fast_ce is not None:      # сумма в fp32: при bf16-логитах CE по токену -- bf16
                return fast_ce(logits, tc).astype(mx.float32).sum()
            return nn.losses.cross_entropy(logits, tc).astype(mx.float32).sum()

        total = mx.array(0.0, dtype=mx.float32)
        for s in range(0, N, chunk):
            # цели -- через замыкание, не аргументом: checkpoint берёт vjp по всем
            # аргументам, а fast.cross_entropy не дифференцируется по целям
            tc = t[s:s + chunk]
            f = _nn_checkpoint(self.head, lambda hc, tc=tc: piece(hc, tc))
            total = total + f(h[s:s + chunk])
        return total / N
