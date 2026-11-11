"""
Гейт читалки .pth (model/convert.py): чтение файла не исполняет код из файла.

`_load_pth_lazy` разбирает pickle своим Unpickler. До 11.11 незнакомое имя уходило в штатный
find_class, то есть файл мог назвать любой вызываемый объект процесса (os.system,
builtins.exec) и получить его вызов с аргументами из файла. Теперь имена -- по белому списку,
остальное -- заглушка без импорта.

Свойства:
  1. файл, чей pickle вызывает os.makedirs(<метка>), читается (или отказывает) БЕЗ появления
     метки; то же через builtins.exec и через posix.system;
  2. обычный словарь тензоров (torch.save; fp32 / fp16 / bf16 / int64, срез со сдвигом в общем
     хранилище, nn.Parameter, тензор ранга 0) читается побитно как torch.load;
  3. настоящий чекпоинт (.testdata 0.1B, если есть) -- все тензоры побитно как torch.load;
  4. find_class не импортирует незнакомые модули (sys.modules не растёт).

Свойства 2-3 требуют torch (в окружении разработки он есть); без него -- пропуск с пометкой.

МУТАЦИИ (PTH_MUT=...): правка в исходник до импорта; гейт обязан упасть. Мутация, подстроки
которой нет или она не единственна, -- СЛОМАНА, а не поймана.

    python tests/test_pth_unpickler.py
    python tests/test_pth_unpickler.py --mutations
"""
import importlib.abc
import importlib.machinery
import io
import os
import pickle
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
MOD = "rwkv_metal/model/convert.py"
MUT = os.environ.get("PTH_MUT", "")
MUTATIONS = {
    # прежнее поведение: незнакомое имя -- штатным импортом
    "import":   ("            return _stub\n",
                 "            return super().find_class(mod, name)\n"),
    # параметр перестал быть тензором
    "param":    ("def _rebuild_parameter(data, *a, **k):\n    return data",
                 "def _rebuild_parameter(data, *a, **k):\n    return None"),
    # сдвиг внутри хранилища потерян
    "offset":   ("            start = self._offset * self._storage.isz",
                 "            start = 0"),
    # тензор ранга 0 остался формы (1,)
    "rank0":    ("            self._cached = arr.reshape(tuple(self._size))",
                 "            self._cached = arr.reshape(tuple(self._size)) if self._size else arr"),
    # bf16 прочитан как fp16
    "bf16":     ("    'BFloat16Storage': ('bf16', 2),", "    'BFloat16Storage': (np.float16, 2),"),
}

if MUT:
    _a, _b = MUTATIONS[MUT]
    _path = os.path.join(ROOT, MOD)
    sys.dont_write_bytecode = True

    class _Loader(importlib.machinery.SourceFileLoader):
        def path_stats(self, path):
            raise OSError
        def get_data(self, path):
            data = super().get_data(path)
            if os.path.abspath(path) == _path:
                data = data.decode("utf-8").replace(_a, _b).encode("utf-8")
            return data

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.origin and os.path.abspath(spec.origin) == _path:
                spec.loader = _Loader(name, spec.origin)
            return spec

    sys.meta_path.insert(0, _Finder())

import numpy as np                                                       # noqa: E402
import mlx.core as mx                                                    # noqa: E402
import importlib                                                         # noqa: E402
# модуль, а не одноимённая функция convert, которую выставляет rwkv_metal.model
C = importlib.import_module("rwkv_metal.model.convert")
assert hasattr(C, "_load_pth_lazy") and hasattr(C, "load_pth")

PTH = os.path.expanduser(os.environ.get(
    "RWKV_PTH", "~/Develop/SwiftRWKV/.testdata/RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth"))


def _evil_pth(path, module, name, args):
    """zip как у torch.save, data.pkl -- вызов module.name(*args) (протокол 2: GLOBAL + REDUCE)."""
    body = (b"\x80\x02c" + module.encode() + b"\n" + name.encode() + b"\n"
            + pickle.dumps(tuple(args), protocol=2)[2:-1] + b"R.")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", body)
        z.writestr("archive/version", "3\n")


def _bits(a):
    a = np.atleast_1d(np.asarray(a))           # вид байтами у массива ранга 0 numpy не даёт
    return a.view(np.uint8) if a.dtype != np.bool_ else a.astype(np.uint8)


def _mx_bits(a: mx.array):
    if a.dtype == mx.bfloat16:
        return _bits(np.array(a.view(mx.uint16)))
    return _bits(np.array(a))


def _same_dtype(a: mx.array, t) -> bool:
    """Тип -- часть ответа: bf16, прочитанный как fp16, побайтно тот же, а числа другие."""
    return str(a.dtype).split(".")[-1] == str(t.dtype).split(".")[-1]


def _torch_bits(t):
    import torch
    if t.dtype == torch.bfloat16:
        return _bits(t.contiguous().view(torch.int16).numpy())
    return _bits(t.contiguous().numpy())


def main():
    tmp = tempfile.mkdtemp(prefix="pth_gate_")

    # 1. код из файла не исполняется
    for i, (module, name, mk) in enumerate([
            ("os", "makedirs", lambda m: (m,)),
            ("builtins", "exec", lambda m: ("import os; os.makedirs(%r)" % m,)),
            ("posix", "system", lambda m: ("mkdir %s" % m,))]):
        marker = os.path.join(tmp, "executed_%d" % i)
        path = os.path.join(tmp, "evil_%d.pth" % i)
        _evil_pth(path, module, name, mk(marker))
        zipfile.ZipFile(path).read("archive/version")   # сам zipfile лениво тянет кодек имён
        before = set(sys.modules)
        try:
            C._load_pth_lazy(path)
        except pickle.UnpicklingError:
            pass                               # отказ допустим, исполнение -- нет
        assert not os.path.exists(marker), "%s.%s из .pth ИСПОЛНЕН" % (module, name)
        assert set(sys.modules) == before, "чтение .pth импортировало: %s" % sorted(set(sys.modules) - before)
    print("  1. os.makedirs / builtins.exec / posix.system из pickle не исполняются, модули не импортируются")

    try:
        import torch
    except ModuleNotFoundError:
        print("  2-3. ПРОПУЩЕНО: нет torch")
        print("ГЕЙТ ПРОЙДЕН (без сверки с torch)")
        return

    # 2. обычный словарь тензоров -- побитно
    g = torch.Generator().manual_seed(0)
    base = torch.randn(6, 8, generator=g)
    sd = {
        "f32": torch.randn(3, 5, generator=g),
        "f16": torch.randn(4, 4, generator=g).half(),
        "bf16": torch.randn(2, 7, generator=g).to(torch.bfloat16),
        "i64": torch.arange(10),
        "view": base[2:5, 1:7][1:],            # сдвиг в общем хранилище (несмежный по строкам -- contiguous ниже)
        "tail": base.reshape(-1)[17:29],       # смежный срез со сдвигом
        "param": torch.nn.Parameter(torch.randn(3, 3, generator=g)),
        "scalar": torch.tensor(2.5),            # ранг 0: форма (), а не (1,)
    }
    sd["view"] = sd["view"].contiguous()
    path = os.path.join(tmp, "plain.pth")
    torch.save(sd, path)
    got = C.load_pth(path)
    ref = torch.load(path, map_location="cpu")
    assert set(got) == set(ref), (sorted(got), sorted(ref))
    for k, t in ref.items():
        t = t.detach()
        assert got[k] is not None, "%s: None вместо тензора" % k
        assert tuple(got[k].shape) == tuple(t.shape), (k, got[k].shape, t.shape)
        assert _same_dtype(got[k], t), "%s: тип %s вместо %s" % (k, got[k].dtype, t.dtype)
        assert np.array_equal(_mx_bits(got[k]), _torch_bits(t)), "%s: байты разошлись" % k
    print("  2. словарь тензоров (fp32, fp16, bf16, int64, срез со сдвигом, Parameter, скаляр) -- побитно как torch.load")

    # 3. настоящий чекпоинт
    if os.path.exists(PTH):
        got = C.load_pth(PTH)
        ref = torch.load(PTH, map_location="cpu", mmap=True)
        assert set(got) == set(ref)
        for k, t in ref.items():
            assert _same_dtype(got[k], t), "%s: тип %s вместо %s" % (k, got[k].dtype, t.dtype)
            assert np.array_equal(_mx_bits(got[k]), _torch_bits(t)), "%s: байты разошлись" % k
        print("  3. %s: %d тензоров побитно как torch.load" % (os.path.basename(PTH), len(ref)))
    else:
        print("  3. НЕ ПРИМЕНИМ: нет %s" % PTH)
    print("ГЕЙТ ПРОЙДЕН")


def all_mutations():
    import subprocess
    src = open(os.path.join(ROOT, MOD), encoding="utf-8").read()
    broken = [k for k, (a, _) in MUTATIONS.items() if src.count(a) != 1]
    for k in broken:
        print(f"  {k:10s} СЛОМАНА: подстрока встречается {src.count(MUTATIONS[k][0])} раз")
    missed = []
    for name in MUTATIONS:
        if name in broken:
            continue
        r = subprocess.run([sys.executable, os.path.abspath(__file__)],
                           env=dict(os.environ, PTH_MUT=name), capture_output=True, text=True)
        why = [l for l in (r.stdout + r.stderr).splitlines() if "Error" in l]
        print(f"  {name:10s} {'ПОЙМАНА' if r.returncode else 'НЕ ПОЙМАНА'}  {(why[-1] if why else '')[:110]}")
        if r.returncode == 0:
            missed.append(name)
    assert not broken and not missed, f"сломаны: {broken}, не пойманы: {missed}"
    print(f"все {len(MUTATIONS)} мутаций пойманы")


if __name__ == "__main__":
    all_mutations() if "--mutations" in sys.argv else main()
