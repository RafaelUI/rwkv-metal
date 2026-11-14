"""
Гейт: официальная инициализация x070 для предобучения (model/x070_init.py) и arch в претрейне.

До 15.11 rk.pretrain() обучал упрощённую RWKV7 (без w0, LayerNorm ln_x, ранг 64): у всех
каналов на старте одно затухание, модель не читается официальным инструментарием. Теперь
умолчание -- RWKV7X070 с официальной инициализацией; прежняя модель -- arch="simple".

Свойства:
  1. x070_init_weights ПОБИТНО равна SwiftRWKV X070Init.weights: sha256 каждого из 207
     тензоров трёх конфигураций (V > C, V < C, L = 1; сиды 0 / 3 / 7) против дампа Swift
     (tests/ref/x070_init_swift_sha256.json);
  2. init_x070 задаёт ВСЕ параметры RWKV7X070 значениями x070_init_weights; модель другой
     архитектуры (RWKV7) -- отказ;
  3. смысл, независимо от Swift: o_proj, cmix.value, LoRA-A -- нули; w0 разводит каналы
     (затухание exp(-0.6065*sigmoid(w0)) от < 0.6 до > 0.99) и с глубиной сдвигается к долгой
     памяти; голова ортогональна с gain 0.5*sqrt(V/C); k_proj в 10 раз уже r/v_proj;
     лосс на старте -- ln V +- 0.5;
  4. другой сид -- другие случайные тензоры, те же детерминированные;
  5. претрейн: умолчание arch = "x070"; pretrain(max_steps=0) сохраняет ровно
     init_x070(сид init_seed) -- ключи x070, значения побитно; arch="simple" -- ключи
     RWKV7; продолжение чекпоинта другой архитектуры -- отказ с подсказкой arch=;
     legacy_token_shift без arch="simple" -- отказ;
  6. шаги обучения x070 идут (grad_accum 1 и 2): лосс конечен, параметры сдвинулись от
     инициализации. До 15.11 шаг тренера брал mx.value_and_grad по ВСЕМУ модулю и падал на
     словаре рангов RWKV7X070 (свойство 5 с max_steps=0 этого не видит). На RWKV7 шаг после
     правки побитно прежний (проверено отдельно, WKV-kvant/work_1115/step_fp.py: 146 массивов).

МУТАЦИИ (INIT_MUT=...): правка в исходник до импорта; гейт обязан упасть.

    python tests/test_x070_init.py
    python tests/test_x070_init.py --mutations
"""
import contextlib
import hashlib
import importlib.abc
import importlib.machinery
import io
import json
import math
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
INIT = "rwkv_metal/model/x070_init.py"
TRAIN = "rwkv_metal/pretrain/trainer.py"
CONF = "rwkv_metal/pretrain/config.py"
MUT = os.environ.get("INIT_MUT", "")
MUTATIONS = {
    # w0 плоский -- как у упрощённой модели
    "flatw0":   (INIT, 'w[tp + "w_lora_B.bias"] = www + 0.5 + zigzag * 2.5',
                       'w[tp + "w_lora_B.bias"] = mx.zeros((C,)) + 0.5'),
    # k_proj не демпфирован
    "kdamp":    (INIT, "low=-s * _fl(0.1), high=s * _fl(0.1)", "low=-s, high=s"),
    # o_proj не ноль (блок на старте не identity)
    "oproj":    (INIT, 'w[tp + "o_proj.weight"] = mx.zeros((C, C))',
                       'w[tp + "o_proj.weight"] = mx.full((C, C), 1e-3)'),
    # LoRA-B без множителя 0.1
    "loraB":    (INIT, 'w[tp + f"{name}_lora_B.weight"] = _ortho_init((rank, C), 0.1).T',
                       'w[tp + f"{name}_lora_B.weight"] = _ortho_init((rank, C), 1.0).T'),
    # усиление головы в квадрате (ошибка, от которой предостерегает X070Init.swift)
    "headgain": (INIT, "head_gain = 0.5 * math.sqrt(V / C) if V > C else 0.5",
                       "head_gain = 0.5 * (V / C) if V > C else 0.5"),
    # без поправки знаков по диагонали R
    "signs":    (INIT, "    out = q * signs.reshape(1, n)", "    out = q"),
    # вес ln_x единичный
    "lnx":      (INIT, '_fl(((layer + 1) / L) ** 0.7)', '1.0'),
    # кривая linear -- в double, одним округлением (а не операциями fp32, как в Swift)
    "f32lin":   (INIT, "linear = mx.array([_fl(_fl(_fl(n) / _fl(C - 1)) - 0.5) for n in range(C)], dtype=mx.float32)",
                       "linear = mx.array([n / (C - 1) - 0.5 for n in range(C)], dtype=mx.float32)"),
    # порядок случайных вызовов: v_proj раньше r_proj
    "order":    (INIT, '        w[tp + "r_proj.weight"] = mx.random.uniform(low=-s, high=s, shape=(C, C))\n'
                       '        w[tp + "k_proj.weight"] = mx.random.uniform(low=-s * _fl(0.1), high=s * _fl(0.1), shape=(C, C))\n'
                       '        w[tp + "v_proj.weight"] = mx.random.uniform(low=-s, high=s, shape=(C, C))',
                       '        w[tp + "v_proj.weight"] = mx.random.uniform(low=-s, high=s, shape=(C, C))\n'
                       '        w[tp + "r_proj.weight"] = mx.random.uniform(low=-s, high=s, shape=(C, C))\n'
                       '        w[tp + "k_proj.weight"] = mx.random.uniform(low=-s * _fl(0.1), high=s * _fl(0.1), shape=(C, C))'),
    # умолчание arch прежнее
    "default":  (CONF, 'arch:       Literal["x070", "simple"] = "x070"',
                       'arch:       Literal["x070", "simple"] = "simple"'),
    # тренер не смотрит на arch
    "ignore":   (TRAIN, '    if cfg.arch == "x070":\n        model = RWKV7X070(cfg)',
                        '    if False:\n        model = RWKV7X070(cfg)'),
    # x070 без инициализации (параметры конструктора)
    "noinit":   (TRAIN, "            model = init_x070(model, seed=cfg.init_seed)", "            pass"),
    # сид инициализации не читается
    "seed":     (TRAIN, "            model = init_x070(model, seed=cfg.init_seed)",
                        "            model = init_x070(model, seed=0)"),
    # чекпоинт чужой архитектуры не проверяется
    "archchk":  (TRAIN, "        _check_checkpoint_arch(model, path, cfg)\n", ""),
    # модель другой архитектуры не отсекается
    "isinst":   (INIT, "    if not isinstance(model, RWKV7X070):", "    if False:"),
    # прежний шаг: градиент по всему модулю
    "vgrad":    (TRAIN, "    value_and_grad = nn.value_and_grad(model, loss_fn)\n\n    def _step(x, y):\n        loss, grads = value_and_grad(x, y)",
                        "    def _step(x, y):\n        loss, grads = mx.value_and_grad(lambda m, x, y: m.loss(x, y).astype(mx.float32))(model, x, y)"),
    "vgradacc": (TRAIN, "    def _micro(x, y):\n        return value_and_grad(x, y)",
                        "    def _micro(x, y):\n        return mx.value_and_grad(lambda m, x, y: m.loss(x, y).astype(mx.float32))(model, x, y)"),
    # накопление без захвата выходов
    "accout":   (TRAIN, "compiled_micro = mx.compile(_micro, inputs=micro_state, outputs=micro_state)",
                        "compiled_micro = mx.compile(_micro, inputs=micro_state)"),
    # legacy_token_shift принимается у x070
    "legacy":   (CONF, '        if self.legacy_token_shift and self.arch != "simple":',
                       '        if False:'),
}

if MUT:
    _mod, _a, _b = MUTATIONS[MUT]
    _path = os.path.join(ROOT, _mod)
    sys.dont_write_bytecode = True

    class _Loader(importlib.machinery.SourceFileLoader):
        def path_stats(self, path):
            raise OSError
        def get_data(self, path):
            data = super().get_data(path)
            if os.path.abspath(path) == _path:
                src = data.decode("utf-8")
                assert src.count(_a) == 1, f"мутация {MUT}: подстрока встречается {src.count(_a)} раз"
                data = src.replace(_a, _b).encode("utf-8")
            return data

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.origin and os.path.abspath(spec.origin) == _path:
                spec.loader = _Loader(name, spec.origin)
            return spec

    sys.meta_path.insert(0, _Finder())

import numpy as np                                                         # noqa: E402
import mlx.core as mx                                                      # noqa: E402
from mlx.utils import tree_flatten                                         # noqa: E402
from rwkv_metal.model.x070_init import x070_init_weights, init_x070        # noqa: E402
from rwkv_metal.model.rwkv7_x070 import RWKV7X070                          # noqa: E402
from rwkv_metal.model.rwkv7 import RWKV7                                   # noqa: E402
from rwkv_metal.pretrain.config import PretrainConfig                      # noqa: E402
from rwkv_metal.pretrain.trainer import pretrain                           # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.array(a).astype(np.float32).reshape(-1)).tobytes()).hexdigest()


def p1_swift():
    print("1. побитно как SwiftRWKV X070Init")
    ref = json.load(open(os.path.join(ROOT, "tests/ref/x070_init_swift_sha256.json")))["tensors"]
    cfgs = sorted({k.split("/")[0] for k in ref})
    check(len(cfgs) == 3 and len(ref) == 207, f"эталон: {len(cfgs)} конфигураций, {len(ref)} тензоров")
    for c in cfgs:
        L, D, V, s = [int(t[1:]) for t in c.split("_")]
        w = x070_init_weights(L, D, V, 64, seed=s)
        keys = {k.split("/", 1)[1] for k in ref if k.startswith(c + "/")}
        check(keys == set(w), f"{c}: ключи как в Swift ({len(keys)})")
        bad = [k for k in sorted(keys & set(w)) if sha(w[k]) != ref[c + "/" + k]["sha256"]]
        check(not bad, f"{c}: все тензоры побитно (расходятся: {bad[:4]})")


def tiny_cfg(**kw):
    base = dict(n_layer=3, n_embd=128, vocab_size=300, head_size=64, ctx_len=32, batch_size=2, max_steps=0)
    base.update(kw)
    return PretrainConfig(**base)


def p2_model():
    print("2. init_x070 задаёт все параметры RWKV7X070")
    cfg = tiny_cfg()
    m = init_x070(RWKV7X070(cfg), seed=3)
    w = x070_init_weights(3, 128, 300, 64, seed=3)
    have = dict(tree_flatten(m.parameters()))
    check(set(have) == set(w), f"ключи модели = ключи инициализации ({len(have)})")
    check(all(bool(mx.array_equal(have[k], w[k]).item()) and have[k].shape == w[k].shape for k in w),
          "значения и формы побитно")
    try:
        init_x070(RWKV7(cfg))
        check(False, "RWKV7 (другая архитектура) -- отказ")
    except TypeError as e:
        check("RWKV7X070" in str(e), f"RWKV7 (другая архитектура) -- отказ ({e})")


def p3_meaning():
    print("3. смысл инициализации")
    L, C, V = 3, 128, 300
    w = x070_init_weights(L, C, V, 64, seed=0)
    zeros = [k for k in w if k.endswith(("o_proj.weight", "cmix.value.weight")) or "_lora_A." in k]
    check(len(zeros) == L * 2 + L * 3 + (L - 1) and all(float(mx.abs(w[k]).max().item()) == 0 for k in zeros),
          f"o_proj, cmix.value, LoRA-A -- нули ({len(zeros)})")
    means = []
    for l in range(L):
        w0 = w[f"blocks.{l}.tmix.w_lora_B.bias"]
        decay = mx.exp(-0.606531 * mx.sigmoid(w0))
        lo, hi = float(decay.min().item()), float(decay.max().item())
        check(lo < 0.6 and hi > 0.99, f"слой {l}: затухание от {lo:.3f} до {hi:.4f} (разброс горизонтов)")
        means.append(float(mx.mean(w0).item()))
    check(all(a > b for a, b in zip(means, means[1:])), f"с глубиной -- к долгой памяти: среднее w0 {[round(x, 3) for x in means]}")
    h = w["head.weight"]
    g = 0.5 * math.sqrt(V / C)
    gram = h.T @ h
    err = float(mx.abs(gram - (g * g) * mx.eye(C)).max().item())
    check(err < 1e-4, f"голова ортогональна, gain 0.5*sqrt(V/C) = {g:.4f} (|HᵀH - g²I| = {err:.2e})")
    kr = float(mx.abs(w["blocks.0.tmix.k_proj.weight"]).max().item()) / float(mx.abs(w["blocks.0.tmix.r_proj.weight"]).max().item())
    check(0.09 < kr < 0.11, f"k_proj в 10 раз уже r_proj ({kr:.4f})")
    cfg = tiny_cfg()
    m = init_x070(RWKV7X070(cfg), seed=0)
    x = mx.random.randint(0, V, (2, 32), key=mx.random.key(11))
    loss = float(m.loss(x, mx.roll(x, -1, axis=1)).item())
    check(abs(loss - math.log(V)) < 0.5, f"лосс на старте {loss:.4f} при ln V = {math.log(V):.4f}")


def p4_seed():
    print("4. сид")
    a = x070_init_weights(2, 128, 200, 64, seed=0)
    b = x070_init_weights(2, 128, 200, 64, seed=1)
    rnd = [k for k in a if k.endswith(("proj.weight", "emb.weight", "head.weight", "_lora_B.weight", "cmix.key.weight"))
           and not k.endswith("o_proj.weight")]
    det = [k for k in a if k not in rnd]
    check(all(not bool(mx.array_equal(a[k], b[k]).item()) for k in rnd), f"случайные тензоры различаются ({len(rnd)})")
    check(all(bool(mx.array_equal(a[k], b[k]).item()) for k in det), f"детерминированные совпадают ({len(det)})")


def run_pretrain(cfg):
    with contextlib.redirect_stdout(io.StringIO()):
        pretrain(cfg)


def p5_pretrain():
    print("5. претрейн")
    check(PretrainConfig().arch == "x070", 'умолчание arch = "x070"')
    with tempfile.TemporaryDirectory() as d:
        data = np.random.default_rng(0).integers(0, 300, 4096).astype(np.uint16)
        tr, va = os.path.join(d, "train.bin"), os.path.join(d, "val.bin")
        data.tofile(tr); data.tofile(va)
        ck = os.path.join(d, "ck_x070")
        cfg = tiny_cfg(train_data=tr, val_data=va, checkpoint_dir=ck, dtype="float32", init_seed=5)
        run_pretrain(cfg)
        saved = mx.load(os.path.join(ck, "rwkv7_3l128d_latest.npz"))
        ref = x070_init_weights(3, 128, 300, 64, seed=5)
        check(set(saved) == set(ref), f"чекпоинт x070: ключи инициализации ({len(saved)})")
        check(set(saved) == set(ref) and all(bool(mx.array_equal(saved[k], ref[k]).item()) for k in ref),
              "max_steps=0 сохраняет ровно init_x070(сид init_seed) побитно")
        cks = os.path.join(d, "ck_simple")
        run_pretrain(tiny_cfg(train_data=tr, val_data=va, checkpoint_dir=cks, dtype="float32", arch="simple"))
        simple = mx.load(os.path.join(cks, "rwkv7_3l128d_latest.npz"))
        want = {k for k, _ in tree_flatten(RWKV7(tiny_cfg(arch="simple")).parameters())}
        check(set(simple) == want, f'arch="simple" -- ключи RWKV7 ({len(simple)})')
        try:
            run_pretrain(tiny_cfg(train_data=tr, val_data=va, checkpoint_dir=ck, dtype="float32", arch="simple"))
            check(False, "продолжение чекпоинта x070 как simple -- отказ")
        except ValueError as e:
            check("arch=" in str(e), f"продолжение чекпоинта x070 как simple -- отказ с подсказкой ({str(e)[:70]}…)")
        try:
            run_pretrain(tiny_cfg(train_data=tr, val_data=va, checkpoint_dir=cks, dtype="float32"))
            check(False, "продолжение чекпоинта simple как x070 -- отказ")
        except ValueError as e:
            check("arch=" in str(e), "продолжение чекпоинта simple как x070 -- отказ с подсказкой")
    try:
        PretrainConfig(legacy_token_shift=True)
        check(False, "legacy_token_shift у x070 -- отказ")
    except ValueError:
        check(True, "legacy_token_shift у x070 -- отказ")


def p6_steps():
    print("6. шаги обучения x070")
    with tempfile.TemporaryDirectory() as d:
        data = np.random.default_rng(1).integers(0, 300, 8192).astype(np.uint16)
        tr, va = os.path.join(d, "train.bin"), os.path.join(d, "val.bin")
        data.tofile(tr); data.tofile(va)
        ref = x070_init_weights(3, 128, 300, 64, seed=0)
        for acc in (1, 2):
            ck = os.path.join(d, f"ck{acc}")
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    pretrain(tiny_cfg(train_data=tr, val_data=va, checkpoint_dir=ck, dtype="float32",
                                      max_steps=3, grad_accum=acc, log_every=1, eval_every=1000, warmup_steps=1))
                ok = True
            except Exception as e:                                       # noqa: BLE001
                ok = False
                check(False, f"grad_accum {acc}: шаги x070 идут ({type(e).__name__}: {str(e)[:60]})")
            if not ok:
                continue
            losses = [float(l.split("loss ")[1].split()[0]) for l in buf.getvalue().splitlines() if l.startswith("step ")]
            check(len(losses) == 3 and all(math.isfinite(x) for x in losses), f"grad_accum {acc}: 3 шага, лосс конечен {losses}")
            saved = mx.load(os.path.join(ck, "rwkv7_3l128d_latest.npz"))
            moved = sum(not bool(mx.array_equal(saved[k], ref[k]).item()) for k in ref)
            check(moved > len(ref) // 2, f"grad_accum {acc}: параметры сдвинулись от инициализации ({moved} из {len(ref)})")


def main():
    p1_swift(); p2_model(); p3_meaning(); p4_seed(); p5_pretrain(); p6_steps()
    print("ИТОГ:", "ЗЕЛЁНЫЙ" if not FAILS else f"КРАСНЫЙ ({len(FAILS)})")
    return 0 if not FAILS else 1


def mutations():
    bad = []
    for name in MUTATIONS:
        r = subprocess.run([sys.executable, "-I", __file__], env={**os.environ, "INIT_MUT": name},
                           capture_output=True, text=True)
        broken = "подстрока встречается" in (r.stdout + r.stderr)
        caught = r.returncode != 0 and not broken
        print(f"  {name:9s} {'СЛОМАНА' if broken else ('ПОЙМАНА' if caught else 'НЕ ПОЙМАНА')}")
        if not caught:
            bad.append(name)
    print("мутации:", "все пойманы" if not bad else f"не пойманы / сломаны: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(mutations() if "--mutations" in sys.argv else main())
