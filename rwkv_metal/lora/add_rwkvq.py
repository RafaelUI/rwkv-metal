"""
QLoRA поверх нативного .rwkvq-квантования (сайдкар из
rwkv_quant.formats.export_mlx), а не стокового mlx.nn.quantize.

Соответствие имён: rwkv-metal (tmix.r_proj/k_proj/v_proj/o_proj,
cmix.key/value, head) <-> официальные ключи .rwkvq (см.
model/convert.py::convert() -- та же официальная схема имён, т.к.
REDUCTION/COMPRESSION калибровались на официальном x070-чекпоинте).

emb.weight ПОКА не подключён: nn.Embedding делает gather по индексам, а
не x@W^T; RwkvqLinear рассчитан на Linear-семантику. Полный dense-декванд
65536x2048 таблицы ради лукапа нескольких строк -- пустая трата, нужен
отдельный indexed-gather-путь -- не сделан.

load_lora_rwkvq_model() -- предпочтительный вход: грузит .pth и сразу
подменяет proj/cmix/head на RwkvqLinear ДО материализации их случайной
bf16-инициализации (см. model/convert.py::load_pretrained_partial
pre_materialize_hook) -- экономит пик памяти ЗАГРУЗКИ, не только
тренировки.
"""
from .lora import LoRALinear, TMIX_TARGETS, _unfreeze_adapters, _param_stats
from .rwkvq_linear import RwkvqLinear
from .rwkvq_native import RwkvqNativeLinear
from .rwkvq_hybrid import RwkvqHybridLinear
import os

import mlx.core as mx

_TMIX_KEY = {"r_proj": "receptance", "k_proj": "key", "v_proj": "value", "o_proj": "output"}


def _backend_for(sidecar_path: str, key: str, native):
    """Класс бэкенда ПО РАСКЛАДКЕ КЛЮЧА, а не один на всю модель.

    Прежде бэкенд выбирался один раз на весь вызов, и это молча
    предполагало, что файл однороден. Файл им и был, пока раскладка была
    одна; у нынешнего пресета REDUCTION квантованные группы лежат в sym, а
    LoRA-ветки -- в asym, и предположение перестало быть верным.
    """
    from .rwkvq_linear import (QUANTIZED_KINDS, RwkvqDenseLinear,
                               RwkvqSymLinear, load_sidecar)
    _, manifest = load_sidecar(sidecar_path)
    if _file_kind(sidecar_path, key) == "dense":
        # Цель лежит в файле плотной (нынешние пресеты: o_proj слоя 0) --
        # это намерение файла, см. докстринг RwkvqDenseLinear.
        return RwkvqDenseLinear
    kind = manifest["tensors"][key].get("kind", "sb6")
    if kind == "sym":
        # Родного quantized_matmul для блока 16 не существует, см.
        # докстринг RwkvqSymLinear. Выбора тут нет, и это не умолчание.
        return RwkvqSymLinear
    if kind not in QUANTIZED_KINDS:
        raise ValueError(
            f"{key}: раскладка {kind!r} QLoRA-базой не поддержана "
            f"(знаем {', '.join(QUANTIZED_KINDS)})")
    if native == "hybrid":
        return RwkvqHybridLinear
    return RwkvqNativeLinear if native else RwkvqLinear


def _finish_load(sidecar_path: str) -> None:
    """Конец сборки модели (07.10): забыть разобранный файл и отдать кеш MLX. Кеш загрузчика
    после сборки держит буферы, которые родному бэкенду уже не нужны (K3-раскладка при
    native=True -- около размера файла); кеш MLX после загрузки -- транзиенты перекладки."""
    from .rwkvq_linear import drop_sidecar_cache
    drop_sidecar_cache(sidecar_path)
    mx.clear_cache()


def _file_kind(sidecar_path: str, key: str):
    """Раскладка ключа по ПОЛНОМУ манифесту .rwkvq (load_sidecar оставляет только квантованные).
    None -- ключа нет либо путь -- прежний сайдкар, а не .rwkvq."""
    from rwkv_quant.formats import codec
    p = os.path.expanduser(sidecar_path)
    if not os.path.isfile(p):
        # прежний сайдкар export_mlx (08.10): его манифест полный, kind берётся из него
        if os.path.exists(p + ".json"):
            import json
            with open(p + ".json") as f:
                return json.load(f)["tensors"].get(key, {}).get("kind")
        return None
    try:
        full, _ = codec.open_rwkvq(p)
    except Exception:                                    # noqa: BLE001 -- не .rwkvq
        return None
    return full["tensors"].get(key, {}).get("kind")


def _check_quantized_coverage(sidecar_path: str, expected_keys) -> None:
    """Каждый ключ, который конфиг СОБИРАЕТСЯ заменить, обязан лежать в
    файле в известной раскладке. Проверяется ДО первой замены.

    Без этой проверки несовпадение вылезало как KeyError на первом же
    ключе: `_load_rwkvq_direct` пропускает всё, чего не умеет, а падает
    уже потребитель -- с именем тензора и без диагноза. На файле нынешнего
    пресета это читалось бы как «нет такого тензора» при том, что тензор
    есть, а не поддержана его раскладка. Разница между «нет» и «не умеем»
    стоит одного прохода по манифесту.
    """
    from rwkv_quant.formats import codec

    from .rwkvq_linear import load_sidecar
    _, loaded = load_sidecar(sidecar_path)
    missing = sorted(k for k in expected_keys if k not in loaded["tensors"])
    # Плотная цель -- не «не умеем», а «файл так решил» (07.10): её берёт
    # RwkvqDenseLinear. rtn / asym / отсутствие ключа -- по-прежнему отказ.
    missing = [k for k in missing if _file_kind(sidecar_path, k) != "dense"]
    if not missing:
        return
    full, _ = codec.open_rwkvq(os.path.expanduser(sidecar_path))
    counts = {}
    for k in missing:
        kind = full["tensors"].get(k, {}).get("kind", "НЕТ В ФАЙЛЕ")
        counts[kind] = counts.get(kind, 0) + 1
    raise ValueError(
        f"QLoRA-база: {len(missing)} из {len(expected_keys)} ключей не "
        f"загрузились квантованными. По раскладкам: "
        + ", ".join(f"{k} -- {v}" for k, v in sorted(counts.items()))
        + f". Первый: {missing[0]}.")


def _replace_targets_with_rwkvq(model, sidecar_path: str, rank: int, alpha: float,
                                 dropout: float, tmix_targets, quantize_cmix: bool,
                                 quantize_head: bool, layers, native: bool = True) -> list:
    """setattr-замена proj/cmix/head на RwkvqLinear/LoRALinear. Без
    freeze()/eval() -- вызывающий код решает, когда их делать (для
    load_lora_rwkvq_model это откладывается до конца, после материализации
    остального bf16, чтобы был один проход eval, а не два).

    native=True (по умолчанию): RwkvqNativeLinear -- перепаковка в
    родной MLX quantized_matmul (быстрее на 15-70% на реальных тензорах,
    см. tests/dev_bench_native_qmm.py; та же кернель-функция, что у
    стокового QLoRA). native=False: RwkvqLinear со своим fused-кернелем
    (rwkvq_kernel.py) -- держим для кросс-проверки/отладки, требует
    меньше one-time setup при загрузке (нет перепаковки битов).
    native="hybrid": RwkvqHybridLinear -- родная упаковка кодов + компактные
    sb6 scale/bias, развёрнутые на лету (см. rwkvq_hybrid.py) -- память
    как у fused-кернеля, но на маленьких тензорах МЕДЛЕННЕЕ native из-за
    launch-overhead разворачивания (см. tests/dev_check_hybrid.py)."""
    n_layer = len(model.blocks)
    _check_quantized_coverage(sidecar_path, _skip_keys_for(
        n_layer, tmix_targets, quantize_cmix, quantize_head, layers)[0])

    def _from_sidecar(key_path, key):
        return _backend_for(key_path, key, native).from_sidecar(key_path, key)

    sel = set(range(n_layer)) if layers is None else set(i % n_layer for i in layers)
    wrapped = []

    for li, blk in enumerate(model.blocks):
        if li not in sel:
            continue
        for name in tmix_targets:
            mod = getattr(blk.tmix, name, None)
            if mod is None:
                continue
            key = f"blocks.{li}.att.{_TMIX_KEY[name]}.weight"
            base = _from_sidecar(sidecar_path, key)
            if rank == 0:
                # только инференс (08.10): база без адаптера, без лишнего
                # матмула на проекцию и без LoRA-параметров
                setattr(blk.tmix, name, base)
                continue
            setattr(blk.tmix, name, LoRALinear(rank=rank, alpha=alpha,
                                                dropout=dropout, base_module=base))
            wrapped.append(f"tmix.{name}")

        if quantize_cmix:
            for name in ("key", "value"):
                key = f"blocks.{li}.ffn.{name}.weight"
                setattr(blk.cmix, name, _from_sidecar(sidecar_path, key))

    if quantize_head:
        model.head = _from_sidecar(sidecar_path, "head.weight")

    return wrapped


def add_lora_rwkvq(model, sidecar_path: str, rank: int = 16, alpha: float = 32.0,
                    dropout: float = 0.0, tmix_targets=TMIX_TARGETS,
                    quantize_cmix: bool = True, quantize_head: bool = True,
                    layers=None, native: bool = True):
    """Как _replace_targets_with_rwkvq, но на УЖЕ полностью загруженной
    (bf16) модели -- удобно для экспериментов, но платит полный пик
    загрузки .pth. Для тренировки с нуля предпочтительнее
    load_lora_rwkvq_model (ленивая загрузка)."""
    wrapped = _replace_targets_with_rwkvq(model, sidecar_path, rank, alpha, dropout,
                                           tmix_targets, quantize_cmix, quantize_head,
                                           layers, native=native)
    model.freeze()
    _unfreeze_adapters(model)
    mx.eval(model.parameters())
    _finish_load(sidecar_path)

    info = _param_stats(model)
    info["wrapped_per_block"] = sorted(set(wrapped))
    info["num_lora_adapters"] = len(wrapped)
    info["quantize_cmix"] = quantize_cmix
    info["quantize_head"] = quantize_head
    return model, info


def _skip_keys_for(n_layer, tmix_targets, quantize_cmix, quantize_head, layers):
    """Официальные ключи, которые НЕ нужно материализовывать из bf16 --
    они всё равно заменяются RwkvqLinear."""
    sel = set(range(n_layer)) if layers is None else set(i % n_layer for i in layers)
    skip = set()
    for i in sel:
        for name in tmix_targets:
            skip.add(f"blocks.{i}.att.{_TMIX_KEY[name]}.weight")
        if quantize_cmix:
            skip.add(f"blocks.{i}.ffn.key.weight")
            skip.add(f"blocks.{i}.ffn.value.weight")
    if quantize_head:
        skip.add("head.weight")
    return skip, n_layer


def _rwkvq_skip_keys(pth_path, tmix_targets, quantize_cmix, quantize_head, layers):
    """То же по .pth: n_layer берётся из pickle-метаданных, дёшево, без
    чтения тела тензоров (см. convert._load_pth_lazy)."""
    from ..model.convert import _load_pth_lazy
    z_lazy = _load_pth_lazy(pth_path)
    n_layer = 1 + max(int(k.split(".")[1]) for k in z_lazy
                      if k.startswith("blocks."))
    return _skip_keys_for(n_layer, tmix_targets, quantize_cmix,
                          quantize_head, layers)


def load_rwkvq_model(rwkvq_path, rank: int = 16, alpha: float = 32.0,
                     dropout: float = 0.0, tmix_targets=TMIX_TARGETS,
                     quantize_cmix: bool = True, quantize_head: bool = True,
                     layers=None, config=None, verbose: bool = True,
                     native: bool = True, param_dtype=None):
    """QLoRA-модель ИЗ ОДНОГО .rwkvq. Ни .pth, ни сайдкара не нужно.

    Прежний вход (load_lora_rwkvq_model) требовал .pth ради тензоров,
    которых нет в сайдкаре: нормировок, token-shift миксов, LoRA-веток,
    эмбеддингов. На 2.9B это 5.9 ГБ ради ~2% тензоров. Полный экспорт
    убрал причину: в .rwkvq лежит всё.

    Чем платим -- измерено: неквантованные ветки приезжают
    деквантованными, база сдвигается на +0.118% ppl на 1.5B и +0.145%
    на 2.9B, две трети сдвига даёт g_lora
    (rwkv-quant/tests/ablate_qlora_lora_source.py). Прежний вход
    оставлен для случая, когда этот сдвиг неприемлем.

    rank=0 -- только инференс (эмбеддинги, реранкер, генерация): проекции
    остаются голыми квантованными слоями, адаптеров нет.

    param_dtype -- тип плотных параметров модели (emb, нормы, миксы, low-rank
    ветки): "fp16" (умолчание с 08.10), "bf16" (прежнее), "fp32"; None --
    RWKVQ_PARAM_DTYPE. Замер -- model/convert.py, PARAM_DTYPES.
    """
    from ..model.convert import load_pretrained_rwkvq
    from rwkv_quant.formats import codec

    rwkvq_path = os.path.expanduser(rwkvq_path)   # "~/..." доходил до загрузчика как есть
    manifest, _ = codec.open_rwkvq(rwkvq_path)
    skip_keys, _ = _skip_keys_for(manifest["n_layer"], tmix_targets,
                                  quantize_cmix, quantize_head, layers)

    wrapped_holder = []

    def hook(m):
        wrapped_holder.extend(_replace_targets_with_rwkvq(
            m, rwkvq_path, rank, alpha, dropout, tmix_targets,
            quantize_cmix, quantize_head, layers, native=native))

    model, cfg = load_pretrained_rwkvq(rwkvq_path, skip_keys, config=config,
                                       verbose=verbose,
                                       pre_materialize_hook=hook,
                                       param_dtype=param_dtype)
    if model is None:
        raise RuntimeError("load_pretrained_rwkvq: конверсия не чистая")

    model.freeze()
    _unfreeze_adapters(model)
    mx.eval(model.parameters())
    _finish_load(rwkvq_path)

    info = _param_stats(model)
    info["wrapped_per_block"] = sorted(set(wrapped_holder))
    info["num_lora_adapters"] = len(wrapped_holder)
    info["quantize_cmix"] = quantize_cmix
    info["quantize_head"] = quantize_head
    info["source"] = "rwkvq-only"
    return model, cfg, info


def load_lora_rwkvq_model(pth_path, sidecar_path, rank: int = 16, alpha: float = 32.0,
                           dropout: float = 0.0, tmix_targets=TMIX_TARGETS,
                           quantize_cmix: bool = True, quantize_head: bool = True,
                           layers=None, config=None, verbose: bool = True,
                           native: bool = True):
    """Загрузка + QLoRA-обвязка ЗА ОДИН заход. proj/cmix/head заменяются
    на RwkvqLinear СРАЗУ после конструирования скелета модели -- ДО того,
    как их случайная bf16-инициализация (полного размера, из
    RWKV7X070.__init__) успевает материализоваться, и ДО того, как
    начинается загрузка+материализация РЕАЛЬНЫХ bf16-данных для
    остальных ~650 тензоров. См. model.convert.load_pretrained_partial.

    Возвращает (model, config, info) -- info как из add_lora_rwkvq.
    """
    from ..model.convert import load_pretrained_partial
    skip_keys, _ = _rwkvq_skip_keys(pth_path, tmix_targets, quantize_cmix, quantize_head, layers)

    wrapped_holder = []

    def hook(m):
        wrapped_holder.extend(_replace_targets_with_rwkvq(
            m, sidecar_path, rank, alpha, dropout, tmix_targets,
            quantize_cmix, quantize_head, layers, native=native))

    model, cfg = load_pretrained_partial(pth_path, skip_keys, config=config, verbose=verbose,
                                          pre_materialize_hook=hook)
    if model is None:
        raise RuntimeError("load_pretrained_partial: конверсия не чистая (см. лог выше)")

    model.freeze()
    _unfreeze_adapters(model)
    mx.eval(model.parameters())
    _finish_load(sidecar_path)

    info = _param_stats(model)
    info["wrapped_per_block"] = sorted(set(wrapped_holder))
    info["num_lora_adapters"] = len(wrapped_holder)
    info["quantize_cmix"] = quantize_cmix
    info["quantize_head"] = quantize_head
    return model, cfg, info
