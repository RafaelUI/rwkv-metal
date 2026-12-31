"""torch-free загрузчик RWKV .pth (torch zip-serialization) → MLX-массивы.

load_pth() материализует ВСЁ сразу (как раньше). _load_pth_lazy() -- то же
самое, но каждый тензор -- _LazyTensor (shape известен из pickle-метаданных
БЕСПЛАТНО, реальное чтение+decompress байтов из zip откладывается до
.materialize()). Нужно для load_pretrained_partial(): пропустить дорогое
чтение+decompress ГИГАБАЙТОВ данных под тензоры, которые всё равно тут же
заменяются сжатыми (rwkv_metal.lora.add_lora_rwkvq) -- иначе платим полный
пик памяти загрузки (~2.3x размера файла, замер загрузки под QLoRA)
за данные, которые тут же выбрасываются.
"""
import io, os, zipfile, pickle
import numpy as np
import mlx.core as mx
from collections import OrderedDict

# имя класса storage -> (numpy dtype | 'bf16', itemsize)
_DT = {
    'FloatStorage': (np.float32, 4), 'HalfStorage': (np.float16, 2),
    'BFloat16Storage': ('bf16', 2), 'DoubleStorage': (np.float64, 8),
    'LongStorage': (np.int64, 8), 'IntStorage': (np.int32, 4),
    'ByteStorage': (np.uint8, 1), 'BoolStorage': (np.bool_, 1),
}

class _Stor:
    def __init__(self, dt, isz, key, numel):
        self.dt, self.isz, self.key, self.numel = dt, isz, key, numel


class _LazyTensor:
    """Развёрнутая torch-тензор-ссылка: shape известен сразу (из pickle),
    сами байты читаются из zip и декодируются в mx.array только в
    .materialize() (закешировано после первого вызова)."""
    __slots__ = ("_zf", "_prefix", "_storage", "_offset", "_size", "_cached")

    def __init__(self, zf, prefix, storage, storage_offset, size):
        self._zf, self._prefix, self._storage = zf, prefix, storage
        self._offset, self._size = storage_offset, size
        self._cached = None

    @property
    def shape(self):
        return tuple(self._size)

    def reshape(self, *shape):
        # convert() дёргает .reshape/.T на МЕЛКИХ тензорах (k_k/k_a/r_k,
        # w/a/g/v-lora) -- те никогда не в skip-наборе, материализация
        # тут дешёвая и ожидаемая (не большой proj/cmix/head).
        return self.materialize().reshape(*shape)

    @property
    def T(self):
        return self.materialize().T

    def materialize(self) -> mx.array:
        if self._cached is None:
            raw = self._zf.read(f"{self._prefix}/data/{self._storage.key}")
            n = 1
            for s in self._size: n *= s
            start = self._offset * self._storage.isz
            sub = raw[start:start + n * self._storage.isz]
            if self._storage.dt == 'bf16':
                arr = mx.array(np.frombuffer(sub, np.uint16).copy()).view(mx.bfloat16)
            else:
                arr = mx.array(np.frombuffer(sub, self._storage.dt).copy())
            self._cached = arr.reshape(tuple(self._size))     # и для ранга 0: () -- не (1,)
        return self._cached


# torch.save словаря с nn.Parameter пишет тензор через эти функции: параметр -- тот же тензор
_PARAM_REBUILD = ('_rebuild_parameter', '_rebuild_parameter_with_state')


def _rebuild_parameter(data, *a, **k):
    return data


def _stub(*a, **k):
    return None


def _load_pth_lazy(path) -> dict:
    """dict[str, _LazyTensor] -- дёшево (только pickle-метаданные, без
    чтения содержимого storage-файлов из zip)."""
    zf = zipfile.ZipFile(path)
    prefix = zf.namelist()[0].split('/')[0]

    def rebuild(storage, storage_offset, size, stride, *a):
        return _LazyTensor(zf, prefix, storage, storage_offset, size)

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name in _DT:
                return ('STOR',) + _DT[name]
            if mod == 'torch._utils' and name in ('_rebuild_tensor_v2', '_rebuild_tensor'):
                return rebuild
            if mod == 'collections' and name == 'OrderedDict':
                return OrderedDict
            if mod == 'torch' and name == 'Size':
                return tuple
            if mod == 'torch._utils' and name in _PARAM_REBUILD:
                return _rebuild_parameter
            # Всё остальное НЕ импортируется (11.11). Штатный find_class отдал бы файлу любой
            # вызываемый объект процесса (os.system, builtins.exec), и pickle вызвал бы его с
            # аргументами из файла: чтение .pth исполняло бы код из .pth. Здесь разбирается
            # только словарь тензоров; незнакомое имя -- заглушка, как раньше было при
            # неудачном импорте. Гейт: tests/test_pth_unpickler.py.
            return _stub
        def persistent_load(self, pid):
            assert pid[0] == 'storage', pid[0]
            _, dt, isz = pid[1]
            return _Stor(dt, isz, str(pid[2]), pid[4])

    return U(io.BytesIO(zf.read(f"{prefix}/data.pkl"))).load()


def load_pth(path):
    lazy = _load_pth_lazy(path)
    return {k: v.materialize() for k, v in lazy.items()}


def _ranks_from_shapes(shape_of, n_layer, D):
    """Ранги low-rank веток (w / a / v / g) -- ПО ФОРМАМ тензоров чекпоинта, формула лишь запасной вариант.

    Формула lora_ranks(D) расходится с выпущенными чекпоинтами: у rwkv7-g1d-0.4b (D=1024) ветка g имеет
    ранг 128, а формула даёт 160 -- и ни .pth, ни .rwkvq этой модели не открывались («конверсия не
    чистая», найдено 07.10). У 0.1B / 1.5B / 2.9B формула совпадает с файлом. shape_of(официальный
    ключ) -> форма либо None; ранг -- меньшая сторона первой найденной blocks.N.att.{w,a,v,g}1."""
    from .rwkv7_x070 import lora_ranks
    ranks = dict(lora_ranks(D))
    for kind in ("w", "a", "v", "g"):
        for i in range(n_layer):
            sh = shape_of(f"blocks.{i}.att.{kind}1")
            if sh is not None:
                ranks[kind] = int(min(sh))
                break
    return ranks


def convert(z, n_layer, H, S, transposed=None):
    """официальные имена x070 -> наши (rwkv7_x070). bf16 сохраняется.

    ОРИЕНТАЦИЯ low-rank -- ДАННЫЕ, А НЕ ТАБЛИЦА ИМЁН (закон 23). Сырой
    world-чекпоинт хранит w/a/v/g{1,2} как [in,out], и им нужен .T. Файл
    .rwkvq с 28.08 квантует LoRA вдоль оси РЕДУКЦИИ, то есть хранит уже
    [out,in], и второй .T там ломает форму (ловилось сверкой состава
    весов: (2048,96) против (96,2048) на всех восьми ключах слоя).
    `transposed` -- карта {ключ: надо ли транспонировать} из
    codec.is_transposed; None = всё сырое, то есть прежнее поведение и
    единственный вариант для пути .pth.
    """
    def T(key):
        a = z[key]
        return a.T if (transposed is None or transposed.get(key, True)) else a
    out = {
        'emb.weight': z['emb.weight'],
        'ln0.weight': z['blocks.0.ln0.weight'], 'ln0.bias': z['blocks.0.ln0.bias'],
        'ln_out.weight': z['ln_out.weight'], 'ln_out.bias': z['ln_out.bias'],
    }
    if 'head.weight' in z:          # у векторной модели головы ЯМ нет (load_pretrained, 01.01)
        out['head.weight'] = z['head.weight']
    for i in range(n_layer):
        b = f'blocks.{i}.'; att = b + 'att.'; ffn = b + 'ffn.'; P = b + 'tmix.'
        out[b + 'ln1.weight'] = z[b + 'ln1.weight']; out[b + 'ln1.bias'] = z[b + 'ln1.bias']
        out[b + 'ln2.weight'] = z[b + 'ln2.weight']; out[b + 'ln2.bias'] = z[b + 'ln2.bias']
        for x in ('x_r', 'x_w', 'x_k', 'x_v', 'x_a', 'x_g'):
            out[P + x] = z[att + x]
        out[P + 'k_k'] = z[att + 'k_k'].reshape(H, S)
        out[P + 'k_a'] = z[att + 'k_a'].reshape(H, S)
        out[P + 'r_k'] = z[att + 'r_k'].reshape(H, S)
        out[P + 'r_proj.weight'] = z[att + 'receptance.weight']
        out[P + 'k_proj.weight'] = z[att + 'key.weight']
        out[P + 'v_proj.weight'] = z[att + 'value.weight']
        out[P + 'o_proj.weight'] = z[att + 'output.weight']
        out[P + 'w_lora_A.weight'] = T(att + 'w1'); out[P + 'w_lora_B.weight'] = T(att + 'w2')
        out[P + 'w_lora_B.bias'] = z[att + 'w0'].reshape(-1)
        out[P + 'a_lora_A.weight'] = T(att + 'a1'); out[P + 'a_lora_B.weight'] = T(att + 'a2')
        out[P + 'a_lora_B.bias'] = z[att + 'a0'].reshape(-1)
        out[P + 'g_lora_A.weight'] = T(att + 'g1'); out[P + 'g_lora_B.weight'] = T(att + 'g2')
        if i > 0:
            out[P + 'v_lora_A.weight'] = T(att + 'v1'); out[P + 'v_lora_B.weight'] = T(att + 'v2')
            out[P + 'v_lora_B.bias'] = z[att + 'v0'].reshape(-1)
        out[P + 'ln_x.weight'] = z[att + 'ln_x.weight']; out[P + 'ln_x.bias'] = z[att + 'ln_x.bias']
        out[b + 'cmix.x_k'] = z[ffn + 'x_k']
        out[b + 'cmix.key.weight'] = z[ffn + 'key.weight']
        out[b + 'cmix.value.weight'] = z[ffn + 'value.weight']
    return out


class _Skipped:
    """Заглушка для тензора, который материализовать не будут.

    `convert()` строит полный словарь имён и обращается к КАЖДОМУ ключу,
    даже если ниже он будет пропущен. Класть туда настоящий вес ради
    того, чтобы его выбросить, -- ровно тот расход, от которого мы
    уходим; поэтому здесь только форма."""
    __slots__ = ("shape",)

    def __init__(self, shape):
        self.shape = tuple(shape)


# ТИП ПЛОТНЫХ ПАРАМЕТРОВ МОДЕЛИ ИЗ .rwkvq (08.10). Всё, что не подменяется
# квантованным модулем (emb, нормировки, миксы, low-rank ветки, small), прежде
# приезжало в bf16, и от него bf16 становился весь остаточный поток, то есть
# счёт всей неквантованной части модели. fp16 -- тот же размер, на три бита
# мантиссы точнее; значения файла (fp16-норма rwkv-quant) в нём точны.
# Замер (tests/_sess/probe_param_dtype_load_0810.py, REDUCTION, отложенный
# текст, истина -- .pth в fp32): KL -4.0% [-5.3; -2.5] на 0.1B, -5.2% [-8.7;
# -2.2] на 1.5B (COMPRESSION 1.5B -0.4%, не значимо); fp32 не лучше fp16.
# Ошибка градиентов адаптеров к fp32-эталону 2.8e-2 -> 1.2e-2 (1.5B), шаг
# обучения 1.5B T=512 и пик те же (ab_param_dtype_speed_0810.py).
# RWKVQ_PARAM_DTYPE=bf16 (или param_dtype=) возвращает прежнее поведение.
PARAM_DTYPES = ("fp16", "bf16", "fp32")


def resolve_param_dtype(param_dtype=None):
    """None -> переменная RWKVQ_PARAM_DTYPE -> "fp16". Принимает строку или mx.Dtype."""
    import mlx.core as mx
    table = {"fp16": mx.float16, "float16": mx.float16, "bf16": mx.bfloat16,
             "bfloat16": mx.bfloat16, "fp32": mx.float32, "float32": mx.float32}
    if param_dtype is None:
        param_dtype = os.environ.get("RWKVQ_PARAM_DTYPE", "fp16")
    if isinstance(param_dtype, str):
        if param_dtype not in table:
            raise ValueError(f"param_dtype {param_dtype!r}: знаем {', '.join(PARAM_DTYPES)}")
        return table[param_dtype]
    if param_dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError(f"param_dtype {param_dtype}: знаем {', '.join(PARAM_DTYPES)}")
    return param_dtype


def load_pretrained_rwkvq(rwkvq_path, skip_official_keys, config=None,
                          verbose=True, pre_materialize_hook=None, param_dtype=None):
    """Как load_pretrained_partial(), но ИСТОЧНИК -- сам .rwkvq, без .pth.

    Зачем. Прежде квантованная база требовала ДВА файла: .rwkvq с
    большими матрицами и .pth ради всего остального -- нормировок,
    token-shift миксов, low-rank LoRA-веток, эмбеддингов. На 2.9B это
    5.9 ГБ, которые качались и читались только чтобы взять из них ~2%
    тензоров. С тех пор как экспорт стал полным, в .rwkvq есть ВСЁ, и
    второй файл не нужен.

    Цена измерена, а не предположена: неквантованные ветки приезжают
    деквантованными, и база сдвигается на +0.118% ppl на 1.5B и +0.145%
    на 2.9B (rwkv-quant/tests/ablate_qlora_lora_source.py). Две трети
    сдвига даёт g_lora; если он окажется дорог, собирайте .rwkvq с
    g_lora=16.

    Читается через rwkv_quant.formats.codec -- numpy, без torch.

    param_dtype: тип плотных параметров (см. PARAM_DTYPES выше); None --
    RWKVQ_PARAM_DTYPE, по умолчанию fp16.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten
    from rwkv_quant.formats import codec
    from ..pretrain.config import PretrainConfig
    from .rwkv7_x070 import RWKV7X070

    pdt = resolve_param_dtype(param_dtype)
    manifest, buf = codec.open_rwkvq(os.path.expanduser(rwkvq_path))
    n_layer = manifest["n_layer"]
    D, S, V = manifest["n_embd"], manifest["head_size"], manifest["vocab_size"]
    H = D // S
    if verbose:
        print(f"rwkvq config: n_layer={n_layer} D={D} H={H} S={S} vocab={V} "
              f"(из манифеста, а не из форм -- формат самоописан)")

    if config is None:
        config = PretrainConfig(
            n_layer=n_layer, n_embd=D, vocab_size=V, head_size=S,
            ctx_len=512, batch_size=1,
            train_data="", val_data="", max_steps=1,
        )

    m = RWKV7X070(config, ranks=_ranks_from_shapes(
        lambda k: manifest["tensors"].get(k, {}).get("shape"), n_layer, D))

    # z: официальные (world) имена -> значения.
    #
    # Заглушка ставится ТОЛЬКО тем sb6-тензорам, которые перечислены в
    # skip_official_keys, то есть которые хук заменит на RwkvqLinear.
    # Прочие sb6 -- например слои вне `layers=` -- обязаны быть
    # развёрнуты: иначе они останутся со случайной инициализацией из
    # RWKV7X070.__init__ и модель будет считать правдоподобную чушь.
    # Ровно это и произошло в первой версии; поймал гейт
    # tests/dev_rwkvq_only_vs_pth.py, сверяющий веса послойно, а не
    # логиты (по логитам это выглядело бы просто "квантование шумит").
    from ..lora.rwkvq_linear import QUANTIZED_KINDS
    skip_set = set(skip_official_keys)
    z, n_deq = {}, 0
    for key, meta in manifest["tensors"].items():
        # РАСКЛАДКИ ПЕРЕЧИСЛЕНЫ МНОЖЕСТВОМ, А НЕ РАВЕНСТВОМ. Условие
        # `kind == "sb6"` было написано, когда квантованная раскладка была
        # одна, и с приходом sym перестало ловить обёрнутые тензоры: они
        # шли в ветку полного декванта, то есть база разворачивалась в
        # плотный bf16 целиком (145 тензоров, ~6 ГБ транзиентов) ради
        # того, чтобы хук тут же заменил её квантованными модулями.
        # По логитам это не видно вовсе -- только по пику памяти.
        # Плотная цель (нынешние пресеты: o_proj слоя 0) тоже заглушка: её
        # читает RwkvqDenseLinear, а деквант здесь был бы выброшенным транзиентом.
        if (meta["kind"] in QUANTIZED_KINDS or meta["kind"] == "dense") and key in skip_set:
            z[key] = _Skipped(meta["shape"])
            continue
        z[key] = _dequant_to(manifest, buf, key, pdt)
        n_deq += 1
    if verbose:
        print(f"деквантовано {n_deq} тензоров, sb6 оставлено заглушками "
              f"{len(z) - n_deq}")

    # Ориентация LoRA берётся из манифеста файла, а не из таблицы
    # имён: с 28.08 она стала свойством ТЕНЗОРА (см. convert).
    orient = {k: codec.is_transposed(manifest, k)
              for k in manifest["tensors"]}
    conv_lazy = convert(z, n_layer, H, S, transposed=orient)

    model_keys = set(k for k, _ in tree_flatten(m.parameters()))
    conv_keys = set(conv_lazy.keys())
    miss, extra = model_keys - conv_keys, conv_keys - model_keys
    if miss or extra:
        print(f"!!! conversion is NOT clean - aborting "
              f"(missing {sorted(miss)[:5]}, extra {sorted(extra)[:5]})")
        return None, config

    if pre_materialize_hook is not None:
        pre_materialize_hook(m)

    skip_official_keys = skip_set
    conv = {}
    for key, val in conv_lazy.items():
        official = _internal_to_official(key, n_layer)
        if official in skip_official_keys or isinstance(val, _Skipped):
            continue
        conv[key] = val

    params = dict(tree_flatten(m.parameters()))
    bad = [(k, tuple(conv[k].shape), tuple(params[k].shape))
           for k in conv if tuple(conv[k].shape) != tuple(params[k].shape)]
    if bad:
        print(f"!!! shape mismatches: {bad[:5]} - aborting")
        return None, config

    if verbose:
        print(f"materialized {len(conv)} tensors, "
              f"skipped {len(conv_lazy) - len(conv)}")
    m.update(tree_unflatten(list(conv.items())))
    mx.eval(m.parameters())
    return m, config


def load_pretrained(pth_path, config=None, verbose=True, param_dtype=None):
    """Load official RWKV-7 x070 weights (.pth) into an RWKV7X070 model.

    torch-free: reads the torch zip/pickle directly into MLX arrays (bf16 kept).
    Architecture (n_layer/D/H/S/vocab) is inferred from the checkpoint; pass an
    explicit `config` to override.

    Args:
        pth_path: path to the official BlinkDL/rwkv-7-world .pth file.
        config:   optional PretrainConfig; if None, inferred from the weights.
        verbose:  print conversion diagnostics.

    Returns:
        (model, config). model is an RWKV7X070 with weights loaded; config is the
        PretrainConfig used to build it. Returns (None, config) if conversion is
        not clean (missing/extra/mismatched keys) so problems fail loudly.

    A quantized `.rwkvq` (rwkv-quant) is accepted too (08.10): the model then
    keeps its projections, FFN and head quantized, with no adapters
    (`lora.load_rwkvq_model(path, rank=0)`), and comes back frozen -- the
    quantized codes have no gradient. Every consumer of load_pretrained
    (inference, embeddings, reranker tools) thereby reads both formats.
    `param_dtype` applies to `.rwkvq` only (dense parameters, fp16 by default,
    see `resolve_param_dtype`); a `.pth` keeps its bf16.
    """
    import os
    from mlx.utils import tree_flatten, tree_unflatten
    from ..pretrain.config import PretrainConfig
    from .rwkv7_x070 import RWKV7X070

    pth_path = os.path.expanduser(pth_path)
    if pth_path.endswith(".rwkvq"):
        from ..lora.add_rwkvq import load_rwkvq_model
        model, cfg, _ = load_rwkvq_model(pth_path, rank=0, config=config, verbose=verbose,
                                         param_dtype=param_dtype)
        return model, cfg
    z = load_pth(pth_path)
    n_layer = 1 + max(int(k.split('.')[1]) for k in z if k.startswith('blocks.'))
    V, D = z['emb.weight'].shape
    H, S = z['blocks.0.att.r_k'].shape
    if verbose:
        print(f"checkpoint config: n_layer={n_layer} D={D} H={H} S={S} vocab={V}")

    if config is None:
        config = PretrainConfig(
            n_layer=n_layer, n_embd=D, vocab_size=V, head_size=S,
            ctx_len=512, batch_size=1,
            train_data="", val_data="", max_steps=1,
        )

    m = RWKV7X070(config, ranks=_ranks_from_shapes(
        lambda k: z[k].shape if k in z else None, n_layer, D))
    conv = convert(z, n_layer, H, S)
    # Файл без головы ЯМ (векторная модель, например rwkv7-0.4b-embed-*.pth, 01.01): вектор --
    # выход базы, голова не нужна. Голова -- нули, модель помечена: model(...) и loss отказывают
    # (иначе тихие равномерные логиты), body / Embedder / реранкер работают.
    no_head = 'head.weight' not in conv
    if no_head:
        conv['head.weight'] = mx.zeros((V, D), dtype=z['emb.weight'].dtype)
        if verbose:
            print("в файле нет head.weight: голова ЯМ -- нули (lm_head_missing); "
                  "model(...)/loss недоступны, body/Embedder работают")

    model_keys = set(k for k, _ in tree_flatten(m.parameters()))
    conv_keys = set(conv.keys())
    miss = model_keys - conv_keys
    extra = conv_keys - model_keys
    md = dict(tree_flatten(m.parameters()))
    bad = [(k, tuple(conv[k].shape), tuple(md[k].shape))
           for k in (model_keys & conv_keys)
           if tuple(conv[k].shape) != tuple(md[k].shape)]

    if verbose:
        print(f"model keys: {len(model_keys)}, converter keys: {len(conv_keys)}")
        print(f"  missing in converter: {len(miss)} {sorted(miss)[:5]}")
        print(f"  extra in converter:   {len(extra)} {sorted(extra)[:5]}")
        print(f"  shape mismatches:     {len(bad)} {bad[:5]}")

    if miss or extra or bad:
        print("!!! conversion is NOT clean - aborting")
        return None, config

    m.update(tree_unflatten(list(conv.items())))
    mx.eval(m.parameters())
    m.lm_head_missing = no_head
    return m, config


def load_pretrained_partial(pth_path, skip_official_keys, config=None, verbose=True, pre_materialize_hook=None):
    """Как load_pretrained(), но НЕ читает+декодирует байты storage'ей для
    тензоров, чей ОФИЦИАЛЬНЫЙ ключ (att.receptance/key/value/output.weight,
    ffn.key/value.weight, head.weight -- см. convert()) есть в
    skip_official_keys. Для них подставляется дешёвый mx.zeros-заглушка
    (сразу же безусловно заменяется вызывающим кодом -- напр.
    rwkv_metal.lora.add_lora_rwkvq -- на RwkvqLinear поверх сжатого
    сайдкара; заглушка никогда не используется в forward).

    Мотивация: load_pretrained грузит ВЕСЬ .pth (пик RSS ~2.3x размера
    файла из-за zip-decompress, замерено -- 3GB файл -> 6.9GB пик) даже
    если 60-70% этих тензоров тут же выбрасываются под QLoRA-замену.
    Здесь этот пик платится только за тензоры, которые ДЕЙСТВИТЕЛЬНО
    остаются в bf16 (emb, LayerNorm, w/a/v/g_lora, токен-шифты).
    """
    import os
    from mlx.utils import tree_flatten, tree_unflatten
    from ..pretrain.config import PretrainConfig
    from .rwkv7_x070 import RWKV7X070

    pth_path = os.path.expanduser(pth_path)
    z_lazy = _load_pth_lazy(pth_path)  # дёшево: только pickle-метаданные
    n_layer = 1 + max(int(k.split('.')[1]) for k in z_lazy if k.startswith('blocks.'))
    V, D = z_lazy['emb.weight'].shape
    H, S = z_lazy['blocks.0.att.r_k'].shape
    if verbose:
        print(f"checkpoint config: n_layer={n_layer} D={D} H={H} S={S} vocab={V}")

    if config is None:
        config = PretrainConfig(
            n_layer=n_layer, n_embd=D, vocab_size=V, head_size=S,
            ctx_len=512, batch_size=1,
            train_data="", val_data="", max_steps=1,
        )

    m = RWKV7X070(config, ranks=_ranks_from_shapes(
        lambda k: z_lazy[k].shape if k in z_lazy else None, n_layer, D))
    conv_lazy = convert(z_lazy, n_layer, H, S)  # дешёвый rename, БЕЗ чтения байт

    # Валидация ключей -- ДО хука: хук меняет структуру дерева параметров
    # (proj/cmix/head -> LoRALinear/RwkvqLinear, другие leaf-имена), сверять
    # нужно с ОРИГИНАЛЬНОЙ x070-архитектурой, иначе miss/extra ложно сработают.
    model_keys = set(k for k, _ in tree_flatten(m.parameters()))
    conv_keys = set(conv_lazy.keys())
    miss = model_keys - conv_keys
    extra = conv_keys - model_keys
    if verbose:
        print(f"model keys: {len(model_keys)}, converter keys: {len(conv_keys)}")
        print(f"  missing in converter: {len(miss)} {sorted(miss)[:5]}")
        print(f"  extra in converter:   {len(extra)} {sorted(extra)[:5]}")
    if miss or extra:
        print("!!! conversion is NOT clean - aborting")
        return None, config

    if pre_materialize_hook is not None:
        # Заменить skip-подмодули (случайная bf16-инициализация из
        # RWKV7X070.__init__, полный размер) на RwkvqLinear СРАЗУ --
        # до того, как ниже начнётся материализация РЕАЛЬНЫХ bf16-данных
        # для остальных 650 тензоров. Иначе случайные заглушки и реальные
        # данные временно сосуществуют в памяти одновременно (замерено:
        # это дало peak ХУЖЕ, чем вообще без ленивой загрузки).
        pre_materialize_hook(m)

    skip_official_keys = set(skip_official_keys)
    n_skipped = n_materialized = 0
    conv = {}
    for key, val in conv_lazy.items():
        official = _internal_to_official(key, n_layer)
        if official in skip_official_keys:
            n_skipped += 1
            continue  # НЕ материализуем -- модуль будет заменён целиком
        conv[key] = val.materialize() if hasattr(val, "materialize") else val
        n_materialized += 1

    bad = [(k, tuple(conv[k].shape), tuple(dict(tree_flatten(m.parameters()))[k].shape))
           for k in conv if tuple(conv[k].shape) != tuple(dict(tree_flatten(m.parameters()))[k].shape)]
    if bad:
        print(f"!!! shape mismatches: {bad[:5]} - aborting")
        return None, config

    if verbose:
        print(f"materialized {n_materialized} tensors, skipped (lazy) {n_skipped}")

    m.update(tree_unflatten(list(conv.items())))
    mx.eval(m.parameters())
    return m, config


def _internal_to_official(key: str, n_layer: int) -> str:
    """Обратная карта convert(): внутреннее имя (tmix.k_proj.weight и т.п.)
    -> официальное (blocks.N.att.key.weight) -- ТОЛЬКО для ключей, которые
    convert() копирует БЕЗ трансформации (проекции/cmix/head; для w/a/v/g
    lora и k_k/k_a/r_k есть .T/.reshape, они никогда не в skip-наборе,
    сюда не попадают)."""
    if key == "head.weight":
        return "head.weight"
    parts = key.split(".")
    if len(parts) >= 4 and parts[0] == "blocks":
        i, rest = parts[1], ".".join(parts[2:])
        m = {
            "tmix.r_proj.weight": f"blocks.{i}.att.receptance.weight",
            "tmix.k_proj.weight": f"blocks.{i}.att.key.weight",
            "tmix.v_proj.weight": f"blocks.{i}.att.value.weight",
            "tmix.o_proj.weight": f"blocks.{i}.att.output.weight",
            "cmix.key.weight": f"blocks.{i}.ffn.key.weight",
            "cmix.value.weight": f"blocks.{i}.ffn.value.weight",
        }
        return m.get(rest, "")
    return ""


def save_converted(pth_path, out_path):
    """Convert an official .pth and save as an MLX safetensors file."""
    from mlx.utils import tree_flatten
    m, _ = load_pretrained(pth_path)
    if m is None:
        return False
    mx.save_safetensors(out_path, dict(tree_flatten(m.parameters())))
    print("saved ->", out_path)
    return True


def _dequant_to_bf16(manifest, buf, key):
    """Прежнее имя (до 08.10): деквант в bf16. См. _dequant_to."""
    import mlx.core as mx
    return _dequant_to(manifest, buf, key, mx.bfloat16)


def _dequant_to(manifest, buf, key, dtype):
    """Деквант ключа сразу в dtype, ПОЛОСАМИ СТРОК.

    Прежде здесь стояло `mx.array(codec.dequant_key(...)).astype(bfloat16)`,
    и на emb 2.9B [65536, 2560] это держало разом три полноразмерные копии:
    fp32 в numpy (640 МБ), её копию в mx (640) и результат (320). emb
    квантованным модулем не подменяется никогда, поэтому цена платилась
    КАЖДУЮ загрузку.

    Каст поэлементный, поэтому полоса даёт ПОБИТОВО тот же результат, что
    каст целого (гейт rwkv-quant/tests/test_dequant_band_parity.py сторожит
    равенство самого декванта, а каст поверх него от нарезки не зависит).
    mx.eval на каждой полосе обязателен: без него граф ленив и все fp32-
    полосы доживают до конца, то есть правка не делает ничего.
    """
    from rwkv_quant.formats import codec
    parts = []
    for _a, _b, band in codec.dequant_key_bands(manifest, buf, key):
        p = mx.array(band).astype(dtype)
        mx.eval(p)
        parts.append(p)
        del band
    if len(parts) == 1:
        return parts[0]
    out = mx.concatenate(parts, axis=0)
    mx.eval(out)
    return out
