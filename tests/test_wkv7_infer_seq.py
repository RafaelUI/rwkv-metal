"""
Гейт ядра инференса WKV с длиной ВХОДОМ (kernel/wkv7.py: _get_infer_seq_kernel, INFER_SEQ).

Прежнее ядро зашивает T константой в исходник (кеш по (H, T)): новая длина -- новая компиляция
шейдера. Новое берёт длину входом `tlen`, одно ядро на число голов. Включается флагом
(INFER_SEQ / WKV_INFER_SEQ=1); умолчание -- выключено.

Свойства (1-3 и 5 -- при включённом флаге):
  0. умолчание выключено: без флага путь прежний (ядра с константой, ядро с длиной входом не
     создаётся);
  1. выход и конечное состояние ПОБИТНО равны ядру с константой на тех же входах: T из
     (2, 3, 16, 33, 257, 512), B из (1, 2), H из (4, 12), ненулевое начальное состояние; длины
     идут вперемежку (одно ядро, разный tlen подряд);
  2. ядро одно на H: после всех длин в _infer_seq_cache столько записей, сколько разных H, а
     ядер с константой для T > 1 не создано;
  3. T == 1 идёт прежним ядром с константой (шаг декода не меняется), ядро с длиной входом для
     него не создаётся;
  4. INFER_SEQ = False возвращает прежние ядра на всех длинах, результат побитно тот же;
  5. под mx.compile выход побитно тот же, что без него.

МУТАЦИИ (SEQ_MUT=...): правка в исходник до импорта; гейт обязан упасть.

    python tests/test_wkv7_infer_seq.py
    python tests/test_wkv7_infer_seq.py --mutations
"""
import importlib
import importlib.abc
import importlib.machinery
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
MOD = "rwkv_metal/kernel/wkv7.py"
MUT = os.environ.get("SEQ_MUT", "")
MUTATIONS = {
    # длина на шаг короче
    "tlen":    ("    uint T    = tlen[0];", "    uint T    = tlen[0] - 1u;"),
    # шаг по времени в адресе -- константой вместо длины
    "stride":  ("        uint base = ((bi*T+t)*H_C+hi)*HEAD_SIZE_C;\n        a_sh[dv]=a[base+dv]; w_sh[dv]=w[base+dv]; k_sh[dv]=k[base+dv];\n        b_sh[dv]=b[base+dv]; r_sh[dv]=r[base+dv];\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n\n        float sa = 0.0f;\n        for (uint dk=0; dk<HEAD_SIZE_C; dk++) sa += h_row[dk]*a_sh[dk];\n        float v_dv = v[base+dv];\n        for (uint dk=0; dk<HEAD_SIZE_C; dk++)\n            h_row[dk] = w_sh[dk]*h_row[dk] + v_dv*k_sh[dk] + sa*b_sh[dk];\n        float y = 0.0f;\n        for (uint dk=0; dk<HEAD_SIZE_C; dk++) y += h_row[dk]*r_sh[dk];\n        out[base+dv] = y;\n\n        // Следующий шаг перезапишет *_sh, пока кто-то ещё читает текущие.\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    for (uint dk=0; dk<HEAD_SIZE_C; dk++) h_out[h_base+dk] = h_row[dk];\n\"\"\"\n    kern = mx.fast.metal_kernel(\n        name=f\"wkv7_infer_seq_{H}\",",
                "        uint base = ((bi*16u+t)*H_C+hi)*HEAD_SIZE_C;\n        a_sh[dv]=a[base+dv]; w_sh[dv]=w[base+dv]; k_sh[dv]=k[base+dv];\n        b_sh[dv]=b[base+dv]; r_sh[dv]=r[base+dv];\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n\n        float sa = 0.0f;\n        for (uint dk=0; dk<HEAD_SIZE_C; dk++) sa += h_row[dk]*a_sh[dk];\n        float v_dv = v[base+dv];\n        for (uint dk=0; dk<HEAD_SIZE_C; dk++)\n            h_row[dk] = w_sh[dk]*h_row[dk] + v_dv*k_sh[dk] + sa*b_sh[dk];\n        float y = 0.0f;\n        for (uint dk=0; dk<HEAD_SIZE_C; dk++) y += h_row[dk]*r_sh[dk];\n        out[base+dv] = y;\n\n        // Следующий шаг перезапишет *_sh, пока кто-то ещё читает текущие.\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    for (uint dk=0; dk<HEAD_SIZE_C; dk++) h_out[h_base+dk] = h_row[dk];\n\"\"\"\n    kern = mx.fast.metal_kernel(\n        name=f\"wkv7_infer_seq_{H}\","),
    # новое ядро не подключено: всё идёт прежними
    "unused":  ("    if INFER_SEQ and T > 1:", "    if False:"),
    # шаг декода ушёл на новое ядро
    "decode":  ("    if INFER_SEQ and T > 1:", "    if INFER_SEQ and T >= 1:"),
    # выключатель не читается
    "noflag":  ("    if INFER_SEQ and T > 1:", "    if T > 1:"),
    # умолчание включено без решения владельца
    "default": ('INFER_SEQ = os.environ.get("WKV_INFER_SEQ", "0") != "0"',
                'INFER_SEQ = os.environ.get("WKV_INFER_SEQ", "1") != "0"'),
    # состояние на выходе не записано
    "nostate": ("        // Следующий шаг перезапишет *_sh, пока кто-то ещё читает текущие.\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    for (uint dk=0; dk<HEAD_SIZE_C; dk++) h_out[h_base+dk] = h_row[dk];\n\"\"\"\n    kern = mx.fast.metal_kernel(\n        name=f\"wkv7_infer_seq_{H}\",",
                "        // Следующий шаг перезапишет *_sh, пока кто-то ещё читает текущие.\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    for (uint dk=0; dk<HEAD_SIZE_C; dk++) h_out[h_base+dk] = h_in[h_base+dk];\n\"\"\"\n    kern = mx.fast.metal_kernel(\n        name=f\"wkv7_infer_seq_{H}\","),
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
K = importlib.import_module("rwkv_metal.kernel.wkv7")                    # noqa: E402

D = K.HEAD_SIZE
LENGTHS = (2, 33, 3, 512, 16, 257, 33, 2)          # вперемежку и с повторами


def rand(rng, B, T, H):
    r, k, v, a, b = [mx.array(rng.standard_normal((B, T, H, D)).astype(np.float32)) * 0.3 for _ in range(5)]
    w = mx.array(np.exp(-0.6 / (1 + np.exp(-rng.standard_normal((B, T, H, D))))).astype(np.float32))
    h = mx.array(rng.standard_normal((B, H, D, D)).astype(np.float32)) * 0.1
    return r, w, k, v, a, b, h


def const_kernel(args):
    """Прежний путь: ядро с T-константой, как в wkv7_infer до 11.11."""
    r = args[0]
    B, T, H, _ = r.shape
    res = K._get_infer_kernel(H, T)(
        inputs=[x.astype(mx.float32) for x in args],
        grid=(B * H, D, 1), threadgroup=(1, D, 1),
        output_shapes=[(B, T, H, D), (B, H, D, D)], output_dtypes=[mx.float32, mx.float32])
    mx.eval(res)
    return res[0], res[1]


def same(a, b):
    return bool(mx.array_equal(a, b).item())


def main():
    rng = np.random.default_rng(0)

    # 0. умолчание выключено, путь без флага -- прежний
    assert "WKV_INFER_SEQ" not in os.environ, "гейт запускается без WKV_INFER_SEQ в среде"
    assert K.INFER_SEQ is False, "умолчание INFER_SEQ включено -- это решение владельца, не правки"
    mx.eval(K.wkv7_infer(*rand(rng, 1, 6, 4)))
    assert list(K._infer_cache) == [(4, 6)] and not K._infer_seq_cache
    print("  0. умолчание выключено: без флага -- ядро с константой")
    K.INFER_SEQ = True

    # 1. побитно к ядру с константой
    cases, seen_h = 0, set()
    for B, H in ((1, 4), (2, 12)):
        for T in LENGTHS:
            args = rand(rng, B, T, H)
            o_new, h_new = K.wkv7_infer(*args); mx.eval(o_new, h_new)
            o_old, h_old = const_kernel(args)
            assert o_new.shape == (B, T, H, D) and h_new.shape == (B, H, D, D)
            assert same(o_new, o_old), f"B={B} H={H} T={T}: выход отличается от ядра с константой"
            assert same(h_new, h_old), f"B={B} H={H} T={T}: состояние отличается от ядра с константой"
            assert float(mx.abs(o_new).max()) > 0 and not same(h_new, args[6]), "вырожденный вход"
            cases += 1; seen_h.add(H)
    print(f"  1. {cases} случаев (T {sorted(set(LENGTHS))}, B 1/2, H 4/12): выход и состояние побитно как у ядра с константой")

    # 2. одно ядро на H; константных для T > 1 самим путём не создано
    K._infer_cache.clear(); K._infer_seq_cache.clear()
    for H in (4, 12):
        for T in (2, 5, 9, 33, 100):
            mx.eval(K.wkv7_infer(*rand(rng, 1, T, H)))
    assert sorted(K._infer_seq_cache) == [4, 12], sorted(K._infer_seq_cache)
    assert not K._infer_cache, f"созданы ядра с константой: {sorted(K._infer_cache)}"
    print("  2. пять длин на два H: два ядра с длиной входом, ни одного с константой")

    # 3. T == 1 -- прежним ядром
    K._infer_cache.clear(); K._infer_seq_cache.clear()
    args = rand(rng, 2, 1, 4)
    o1, h1 = K.wkv7_infer(*args); mx.eval(o1, h1)
    assert list(K._infer_cache) == [(4, 1)] and not K._infer_seq_cache, (list(K._infer_cache), list(K._infer_seq_cache))
    o1c, h1c = const_kernel(args)
    assert same(o1, o1c) and same(h1, h1c)
    print("  3. T = 1 идёт ядром с константой (шаг декода не тронут)")

    # 4. выключатель
    K._infer_cache.clear(); K._infer_seq_cache.clear()
    K.INFER_SEQ = False
    try:
        args = rand(rng, 1, 7, 4)
        o_off, h_off = K.wkv7_infer(*args); mx.eval(o_off, h_off)
        assert list(K._infer_cache) == [(4, 7)] and not K._infer_seq_cache
    finally:
        K.INFER_SEQ = True
    o_on, h_on = K.wkv7_infer(*args); mx.eval(o_on, h_on)
    assert same(o_on, o_off) and same(h_on, h_off) and list(K._infer_seq_cache) == [4]
    print("  4. INFER_SEQ = False -- прежние ядра; результат побитно тот же")

    # 5. под mx.compile
    args = rand(rng, 1, 11, 4)
    eager = K.wkv7_infer(*args); mx.eval(eager)
    comp = mx.compile(lambda *xs: K.wkv7_infer(*xs))(*args); mx.eval(comp)
    assert same(comp[0], eager[0]) and same(comp[1], eager[1])
    args2 = rand(rng, 1, 11, 4)
    eager2 = K.wkv7_infer(*args2); mx.eval(eager2)
    comp2 = mx.compile(lambda *xs: K.wkv7_infer(*xs))(*args2); mx.eval(comp2)
    assert same(comp2[0], eager2[0]) and not same(comp2[0], comp[0])
    print("  5. под mx.compile -- побитно как без него")
    K.INFER_SEQ = False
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
                           env=dict(os.environ, SEQ_MUT=name), capture_output=True, text=True)
        why = [l for l in (r.stdout + r.stderr).splitlines() if "Error" in l]
        print(f"  {name:10s} {'ПОЙМАНА' if r.returncode else 'НЕ ПОЙМАНА'}  {(why[-1] if why else '')[:110]}")
        if r.returncode == 0:
            missed.append(name)
    assert not broken and not missed, f"сломаны: {broken}, не пойманы: {missed}"
    print(f"все {len(MUTATIONS)} мутаций пойманы")


if __name__ == "__main__":
    all_mutations() if "--mutations" in sys.argv else main()
