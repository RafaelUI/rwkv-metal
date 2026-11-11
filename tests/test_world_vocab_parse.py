"""
Гейт разбора словаря World (tokenizer/world_tokenizer.py): файл словаря -- данные, не код.

До 11.11 каждая строка словаря шла в eval() (так в эталоне BlinkDL): файл словаря, полученный
вместе с моделью, мог исполнить что угодно при создании токенизатора. Теперь --
ast.literal_eval.

Свойства:
  1. таблица токенов словаря пакета побайтно та же, что давал eval (все id и байты; эталон
     считается здесь же прежним способом);
  2. токены и обратное декодирование на тексте (ru / en / zh / код / эмодзи) не изменились
     относительно таблицы, собранной через eval;
  3. строка словаря с вызовом вместо литерала не исполняется: метка не появляется, конструктор
     отказывает.

МУТАЦИИ (VOCAB_MUT=...): правка в исходник до импорта; гейт обязан упасть.

    python tests/test_world_vocab_parse.py
    python tests/test_world_vocab_parse.py --mutations
"""
import importlib
import importlib.abc
import importlib.machinery
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
MOD = "rwkv_metal/tokenizer/world_tokenizer.py"
MUT = os.environ.get("VOCAB_MUT", "")
MUTATIONS = {
    # прежнее поведение
    "eval":   ("                x = literal_eval(l[l.index(' '):l.rindex(' ')])",
               "                x = eval(l[l.index(' '):l.rindex(' ')])"),
    # байтовые токены прочитаны строками
    "bytes":  ("                x = x.encode(\"utf-8\") if isinstance(x, str) else x",
               "                x = x.encode(\"utf-8\") if isinstance(x, str) else str(x).encode(\"utf-8\")"),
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

W = importlib.import_module("rwkv_metal.tokenizer.world_tokenizer")       # noqa: E402
VOCAB = os.path.join(ROOT, "rwkv_metal", "tokenizer", "rwkv_vocab_v20230424.txt")
TEXT = ("Привет, мир! The quick brown fox — 敏捷的棕色狐狸 🦊\n"
        "def f(x):\n    return x ** 2  # комментарий\n\tтабуляция и «кавычки» \\x00 \\n")


def _table_by_eval(path):
    """Эталон: таблица так, как её строил прежний код."""
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for l in f:
            idx = int(l[:l.index(' ')])
            x = eval(l[l.index(' '):l.rindex(' ')])        # файл пакета, не чужой
            x = x.encode("utf-8") if isinstance(x, str) else x
            assert isinstance(x, bytes) and len(x) == int(l[l.rindex(' '):])
            out[idx] = x
    return out


def main():
    ref = _table_by_eval(VOCAB)
    tok = W.WorldTokenizer(VOCAB)
    assert tok.idx2token == ref, "таблица токенов отличается от эталона (eval)"
    n_bytes = sum(1 for v in ref.values() if not _is_utf8(v))
    assert n_bytes > 0, "в словаре нет байтовых токенов -- свойство вырождено"
    print("  1. таблица %d токенов (из них %d не-UTF-8 байтовых) побайтно как у eval" % (len(ref), n_bytes))

    ids = tok.encode(TEXT)
    assert tok.decode(ids) == TEXT, "decode(encode(x)) != x"
    assert b"".join(ref[i] for i in ids) == TEXT.encode("utf-8")
    assert all(0 < i < 65536 for i in ids) and len(ids) < len(TEXT.encode("utf-8"))
    print("  2. текст (ru / en / zh / код / эмодзи): %d токенов, обратимо" % len(ids))

    tmp = tempfile.mkdtemp(prefix="vocab_gate_")
    marker = os.path.join(tmp, "executed")
    bad = os.path.join(tmp, "vocab.txt")
    payload = "__import__('os').makedirs(%r) or 'a'" % marker
    with open(bad, "w", encoding="utf-8") as f:
        f.write("1 'a' 1\n")
        f.write("2 %s 1\n" % payload)
    refused = False
    try:
        W.WorldTokenizer(bad)
    except (ValueError, SyntaxError):
        refused = True
    assert not os.path.exists(marker), "строка словаря ИСПОЛНЕНА"
    assert refused, "словарь с вызовом вместо литерала принят"
    print("  3. строка словаря с вызовом не исполняется, конструктор отказывает")
    print("ГЕЙТ ПРОЙДЕН")


def _is_utf8(b):
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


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
                           env=dict(os.environ, VOCAB_MUT=name), capture_output=True, text=True)
        why = [l for l in (r.stdout + r.stderr).splitlines() if "Error" in l]
        print(f"  {name:10s} {'ПОЙМАНА' if r.returncode else 'НЕ ПОЙМАНА'}  {(why[-1] if why else '')[:110]}")
        if r.returncode == 0:
            missed.append(name)
    assert not broken and not missed, f"сломаны: {broken}, не пойманы: {missed}"
    print(f"все {len(MUTATIONS)} мутаций пойманы")


if __name__ == "__main__":
    all_mutations() if "--mutations" in sys.argv else main()
