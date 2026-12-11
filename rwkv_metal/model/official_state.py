"""Обмен начальным состоянием с официальным форматом RWKV-PEFT (12.12).

Официальный файл состояния -- torch `.pth` со словарём `blocks.N.att.time_state`
формы [H, S, S] (bf16 или fp32), по тензору на слой, слои с нуля подряд. Сдвигов
token-shift в нём нет: потребитель стартует их с нулей.

Раскладка: time_state[h, v, k] -- строка -- индекс value, столбец -- key (официальный
питоновский инференс: S = S * w[k] + v kᵀ + (S a) bᵀ, y = S r). Это ровно наше
`RWKVState.wkv[l, 0]` (h[dv][dk] в ядрах rwkv-metal), транспонировать не нужно.
Сверено по rwkv_lightning_cuda (src/io/bf16_state.cpp читает файл как
values[h*4096 + v*64 + k] и транспонирует уже в СВОЮ раскладку ядра [k][v]).
Гейт: tests/test_official_state.py (шаг рекуррентности по официальной формуле на
загруженном файле = наш wkv7_step; транспонированный файл -- не равен).

torch не нужен ни для чтения (model/convert.py, разбор без импорта), ни для записи:
pickle протокола 2 собирается здесь по опкодам, архив -- zip без сжатия с записями,
выровненными на 64 байта (как пишет torch.save).

    save_official_state("task.pth", state)          # RWKVState батча 1
    state = load_official_state("task.pth", model)  # сдвиги -- нули
"""
import io
import struct
import zipfile
from typing import Optional

import numpy as np
import mlx.core as mx

from .state import RWKVState

_SUFFIX = ".att.time_state"


# ── запись: pickle по опкодам (без torch) ────────────────────────────────────

def _s(text: str) -> bytes:                       # BINUNICODE
    b = text.encode("utf-8")
    return b"X" + struct.pack("<I", len(b)) + b


def _i(v: int) -> bytes:
    if 0 <= v < 256:
        return b"K" + bytes([v])                  # BININT1
    if 0 <= v < 65536:
        return b"M" + struct.pack("<H", v)        # BININT2
    return b"J" + struct.pack("<i", v)            # BININT


def _g(mod: str, name: str) -> bytes:             # GLOBAL
    return b"c" + mod.encode() + b"\n" + name.encode() + b"\n"


def _tuple(*items: bytes) -> bytes:
    return b"(" + b"".join(items) + b"t"


def _ordered_dict() -> bytes:
    return _g("collections", "OrderedDict") + b")R"


def _pickle_tensors(entries) -> bytes:
    """entries: [(имя, тип storage, ключ, форма)]; тензоры непрерывные, смещение 0."""
    out = [b"\x80\x02", _ordered_dict(), b"("]
    for name, stype, key, shape in entries:
        numel = int(np.prod(shape))
        stride, acc = [], 1
        for d in reversed(shape):
            stride.insert(0, acc)
            acc *= d
        pid = _tuple(_s("storage"), _g("torch", stype), _s(key), _s("cpu"), _i(numel))
        args = _tuple(pid + b"Q", _i(0), _tuple(*map(_i, shape)), _tuple(*map(_i, stride)),
                      b"\x89", _ordered_dict())
        out += [_s(name), _g("torch._utils", "_rebuild_tensor_v2"), args, b"R"]
    out += [b"u", b"."]
    return b"".join(out)


def _write_aligned(zf: zipfile.ZipFile, fp, name: str, data: bytes, align: int = 64):
    """Запись без сжатия; данные начинаются на границе `align` (поле extra 'FB', как у torch)."""
    zi = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    zi.compress_type = zipfile.ZIP_STORED
    off = fp.tell() + 30 + len(name.encode()) + 4
    pad = (align - off % align) % align
    zi.extra = b"FB" + struct.pack("<H", pad) + b"Z" * pad
    zf.writestr(zi, data)


def save_official_state(path: str, state: RWKVState, dtype: str = "bfloat16",
                        allow_drop_shifts: bool = False):
    """Записать WKV-часть состояния (батч 1) как официальный .pth.

    dtype: "bfloat16" (как RWKV-PEFT) или "float32". Ненулевые сдвиги token-shift
    официальный формат не несёт: без allow_drop_shifts=True это ошибка (состояние
    после промпта с ними отличается от состояния без них)."""
    assert state.batch == 1, "нужно состояние батча 1"
    if not allow_drop_shifts:
        nz = mx.abs(state.tmix_shift).max().item() + mx.abs(state.cmix_shift).max().item()
        if nz > 0:
            raise ValueError("у состояния ненулевые сдвиги token-shift, а официальный формат "
                             "их не хранит; allow_drop_shifts=True -- записать без них")
    L = state.n_layer
    stype = {"bfloat16": "BFloat16Storage", "float32": "FloatStorage"}[dtype]
    entries, blobs = [], []
    for l in range(L):
        a = state.wkv[l, 0]
        if dtype == "bfloat16":
            raw = np.array(a.astype(mx.bfloat16).view(mx.uint16), copy=False).tobytes()
        else:
            raw = np.array(a.astype(mx.float32), copy=False).tobytes()
        entries.append((f"blocks.{l}{_SUFFIX}", stype, str(l), tuple(a.shape)))
        blobs.append(raw)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        _write_aligned(zf, buf, "archive/data.pkl", _pickle_tensors(entries))
        _write_aligned(zf, buf, "archive/byteorder", b"little")
        for l, raw in enumerate(blobs):
            _write_aligned(zf, buf, f"archive/data/{l}", raw)
        _write_aligned(zf, buf, "archive/version", b"3\n")
    with open(path, "wb") as f:
        f.write(buf.getvalue())


# ── чтение ───────────────────────────────────────────────────────────────────

def load_official_state(path: str, model=None) -> RWKVState:
    """Официальный .pth -> RWKVState батча 1 (wkv в fp32, сдвиги -- нули в fp32).
    Посторонние тензоры игнорируются; слои обязаны идти с нуля подряд, формы --
    одинаковые квадратные [H, S, S]. model -- проверить контракт (слои, головы, S)."""
    from .convert import _load_pth_lazy
    z = _load_pth_lazy(path)
    layers = {}
    for k, v in z.items():
        if k.startswith("blocks.") and k.endswith(_SUFFIX):
            layers[int(k[len("blocks."):-len(_SUFFIX)])] = v
    if not layers:
        raise ValueError(f"{path}: нет тензоров blocks.N{_SUFFIX}")
    L = len(layers)
    if sorted(layers) != list(range(L)):
        raise ValueError(f"{path}: слои не подряд с нуля: {sorted(layers)}")
    shapes = {tuple(t.shape) for t in layers.values()}
    if len(shapes) != 1:
        raise ValueError(f"{path}: разные формы состояния по слоям: {shapes}")
    (shape,) = shapes
    if len(shape) != 3 or shape[1] != shape[2]:
        raise ValueError(f"{path}: ожидается [H, S, S], форма {shape}")
    H, S = shape[0], shape[1]
    if model is not None:
        from .initial_state import contract
        c = contract(model)
        want = (c["n_layer"], c["n_head"], c["head_size"])
        if (L, H, S) != want:
            raise ValueError(f"{path}: состояние (слоёв {L}, голов {H}, S {S}) -- не от этой "
                             f"модели (слоёв {want[0]}, голов {want[1]}, S {want[2]})")
    wkv = mx.stack([layers[l].materialize().astype(mx.float32) for l in range(L)])[:, None]
    D = H * S
    z0 = mx.zeros((L, 1, 1, D), dtype=mx.float32)
    return RWKVState(wkv=wkv, tmix_shift=z0, cmix_shift=z0)
