"""pytest собирает только файлы с функциями test_*.

Большинство гейтов здесь -- скрипты (`python tests/<гейт>.py`): они считают на уровне модуля
и зовут sys.exit, и `pytest tests/` на их импорте падал с INTERNALERROR, не дойдя до тестов
ядра. Скрипты из сбора исключаются по содержимому, а не по списку имён: новый гейт-скрипт
попадает сюда сам.
"""
import os
import re

_HERE = os.path.dirname(os.path.abspath(__file__))


def _is_pytest_style(name):
    with open(os.path.join(_HERE, name), encoding="utf-8") as f:
        return re.search(r"(?m)^def test_", f.read()) is not None


collect_ignore = sorted(
    n for n in os.listdir(_HERE)
    if n.endswith(".py") and n != "conftest.py" and not _is_pytest_style(n))
