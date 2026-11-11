"""
Гейт версии: одно число в трёх местах -- pyproject.toml ([project] version),
rwkv_metal/__init__.py (__version__) и верхний заголовок CHANGELOG.md.

Тег 0.4.0 вышел с __version__ = "0.3.0": pyproject и CHANGELOG подняли, строку в пакете
забыли, и `rwkv_metal.__version__` у пользователя расходился с `pip show`. Файлы читаются
текстом, пакет не импортируется (импорт тянет mlx и Metal).

Отрицательный контроль: копия дерева с испорченной строкой в каждом из трёх мест обязана
дать расхождение -- иначе гейт сравнивал бы число само с собой.

    python tests/test_version.py
"""
import os
import re
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = {
    "pyproject": ("pyproject.toml", r'(?m)^version\s*=\s*"([^"]+)"'),
    "package":   ("rwkv_metal/__init__.py", r'(?m)^__version__\s*=\s*"([^"]+)"'),
    "changelog": ("CHANGELOG.md", r'(?m)^## (\d+\.\d+\.\d+)\b'),
}


def versions(root):
    out = {}
    for name, (rel, pat) in FILES.items():
        text = open(os.path.join(root, rel), encoding="utf-8").read()
        m = re.search(pat, text)
        assert m, "%s: версия не найдена по шаблону %s" % (rel, pat)
        out[name] = m.group(1)
    return out


def main():
    v = versions(ROOT)
    assert len(set(v.values())) == 1, "версии расходятся: %s" % v
    print("  версия %s: pyproject, __version__, CHANGELOG" % v["pyproject"])

    for name, (rel, pat) in FILES.items():
        tmp = tempfile.mkdtemp(prefix="ver_gate_")
        for _, (r, _) in FILES.items():
            os.makedirs(os.path.dirname(os.path.join(tmp, r)), exist_ok=True)
            shutil.copy2(os.path.join(ROOT, r), os.path.join(tmp, r))
        p = os.path.join(tmp, rel)
        text = open(p, encoding="utf-8").read()
        m = re.search(pat, text)
        text = text[:m.start(1)] + "9.9.9" + text[m.end(1):]
        open(p, "w", encoding="utf-8").write(text)
        bad = versions(tmp)
        assert len(set(bad.values())) == 2 and bad[name] == "9.9.9", (name, bad)
        shutil.rmtree(tmp)
    print("  отрицательный контроль: порча каждого из трёх мест видна")
    print("ГЕЙТ ПРОЙДЕН")


if __name__ == "__main__":
    main()
