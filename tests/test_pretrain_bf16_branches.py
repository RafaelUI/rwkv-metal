"""ГЕЙТ ГИБРИДА PRETRAIN (31.12): PretrainConfig.bf16_branches -- поток fp32, ветви bf16.

Гибрид = флаги модуля x070 CAST_WKV_OUTPUT + RESID_FP32 + LNX_FP32 (GroupNorm ln_x над fp32-выходом
WKV, с 01.01) на время pretrain(). Гейт проверяет:

1. УМОЛЧАНИЯ: поле выключено, флаги модуля выключены.
2. CLI: --bf16_branches доходит до PretrainConfig; без него поле не выставляется.
3. ПРОВОДКА pretrain(): вкл. -- внутри прогона (CAST, RESID) == (True, True), с cast_wkv_output
   вместе -- то же; выкл. -- флаги модуля НЕ трогаются (выкл. -- побитно прежнее), какими бы они
   ни были на входе; после прогона, в т. ч. после исключения, -- прежние; arch="simple" -- отказ.
4. СЕМАНТИКА в модели (L=4, D=128, bf16, веса со случайным шумом -- на инициализации x070
   o_proj и value нулевые, ветви ничего не дают): при гибриде поток между блоками fp32, выход
   body (вход головы) -- bf16, выход ветви time-mix -- bf16 (приведение после ln_x случилось), логиты
   отличаются от прежнего пути, от чистого bf16 и от гибрида без LNX_FP32 (флаг действует);
   при чистом bf16 поток bf16; прежний путь -- поток fp32 (утечка из ядра WKV).

МУТАЦИОННЫЕ КРЫШКИ (BB_MUT=...): правка вносится в исходник до импорта, гейт обязан упасть.

    python -m pytest -q tests/test_pretrain_bf16_branches.py
    python tests/test_pretrain_bf16_branches.py --mutations
"""
import importlib.abc
import importlib.machinery
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MUT = os.environ.get("BB_MUT", "")
CFG = "rwkv_metal/pretrain/config.py"
CLI = "rwkv_metal/pretrain/cli.py"
TRN = "rwkv_metal/pretrain/trainer.py"
X070 = "rwkv_metal/model/rwkv7_x070.py"
MUTATIONS = {
    "default":   (CFG, "    bf16_branches: bool = False", "    bf16_branches: bool = True"),
    "cli":       (CLI, '        "bf16_branches":   args.bf16_branches,\n', ""),
    "noresid":   (TRN, "        _x070.RESID_FP32 = True\n        _x070.LNX_FP32 = True", "        _x070.LNX_FP32 = True"),
    "nolnx":     (TRN, "        _x070.RESID_FP32 = True\n        _x070.LNX_FP32 = True", "        _x070.RESID_FP32 = True"),
    "lnx_pre":   (X070, "        if CAST_WKV_OUTPUT and not LNX_FP32:", "        if CAST_WKV_OUTPUT:"),
    "lnx_post":  (X070, "        if CAST_WKV_OUTPUT and LNX_FP32:\n            out = out.astype(x.dtype)", "        if False:\n            out = out.astype(x.dtype)"),
    "nocast":    (TRN, "    if cast or hyb:\n        _x070.CAST_WKV_OUTPUT = True", "    if cast:\n        _x070.CAST_WKV_OUTPUT = True"),
    "touch":     (TRN, "    if hyb:                         # гибрид", "    _x070.RESID_FP32 = hyb\n    if hyb:                         # гибрид"),
    "norestore": (TRN, "        _x070.CAST_WKV_OUTPUT, _x070.RESID_FP32, _x070.LNX_FP32 = saved", "        pass"),
    "noarch":    (TRN, "    if (cast or hyb) and cfg.arch != \"x070\":", "    if False:"),
    "branch":    (X070, "    if RESID_FP32 and y.dtype != ln.weight.dtype:", "    if False:"),
    "stream":    (X070, "        if RESID_FP32:\n            x = x.astype(mx.float32)", "        if False:\n            x = x.astype(mx.float32)"),
}

if MUT and __name__ != "__main__":
    assert MUT in MUTATIONS, f"нет мутации {MUT}"
    _target, _a, _b = MUTATIONS[MUT]
    _target_path = os.path.join(ROOT, _target)
    sys.dont_write_bytecode = True

    class _Loader(importlib.machinery.SourceFileLoader):
        def path_stats(self, path):            # мимо кэша байткода
            raise OSError
        def get_data(self, path):
            data = super().get_data(path)
            if os.path.abspath(path) == _target_path:
                src = data.decode("utf-8")
                assert src.count(_a) == 1, f"мутация {MUT}: подстрока встречается {src.count(_a)} раз"
                data = src.replace(_a, _b).encode("utf-8")
            return data

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.origin and os.path.abspath(spec.origin) == _target_path:
                spec.loader = _Loader(name, spec.origin)
            return spec

    sys.meta_path.insert(0, _Finder())


def _main_mutations():
    bad = []
    for name in MUTATIONS:
        env = dict(os.environ, BB_MUT=name)
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", __file__],
                           env=env, cwd=ROOT, capture_output=True, text=True)
        caught = r.returncode != 0
        print(f"  {name:10s} {'поймана' if caught else 'НЕ ПОЙМАНА'}")
        if not caught:
            bad.append(name)
    print("все крышки держат" if not bad else f"не пойманы: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__" and "--mutations" in sys.argv:
    _main_mutations()

import mlx.core as mx                      # noqa: E402
import numpy as np                         # noqa: E402
import pytest                              # noqa: E402
from mlx.utils import tree_flatten, tree_unflatten   # noqa: E402

import importlib                           # noqa: E402
import rwkv_metal.model.rwkv7_x070 as x070            # noqa: E402
# rwkv_metal.pretrain как атрибут пакета -- функция pretrain (реэкспорт), поэтому через import_module
cli = importlib.import_module("rwkv_metal.pretrain.cli")              # noqa: E402
trainer = importlib.import_module("rwkv_metal.pretrain.trainer")      # noqa: E402
from rwkv_metal.model.x070_init import init_x070      # noqa: E402
from rwkv_metal.pretrain.config import PretrainConfig  # noqa: E402

FLAGS = ("CAST_WKV_OUTPUT", "RESID_FP32", "LNX_FP32")


def _flags():
    return tuple(getattr(x070, f) for f in FLAGS)


def _set(v):
    for f, b in zip(FLAGS, v):
        setattr(x070, f, b)


@pytest.fixture(autouse=True)
def _clean_flags():
    _set((False, False, False))
    yield
    _set((False, False, False))


def _cfg(**kw):
    base = dict(train_data="a.bin", val_data="b.bin", n_layer=2, n_embd=64, vocab_size=256,
                head_size=64, ctx_len=16, batch_size=1, resume=False, wandb=False)
    base.update(kw)
    return PretrainConfig(**base)


# ── 1. умолчания ─────────────────────────────────────────────────────────────

def test_defaults():
    c = _cfg()
    assert c.bf16_branches is False and c.cast_wkv_output is False
    assert _flags() == (False, False, False)


# ── 2. CLI ───────────────────────────────────────────────────────────────────

def _cli_cfg(argv, monkeypatch):
    got = []
    monkeypatch.setattr(cli, "pretrain", lambda cfg: got.append(cfg))
    cli.main(["--train_data", "a.bin", "--val_data", "b.bin"] + argv)
    assert len(got) == 1
    return got[0]


def test_cli(monkeypatch):
    assert _cli_cfg(["--bf16_branches"], monkeypatch).bf16_branches is True
    c = _cli_cfg([], monkeypatch)
    assert c.bf16_branches is False and c.cast_wkv_output is False


# ── 3. проводка pretrain() ───────────────────────────────────────────────────

def _inside(cfg, monkeypatch, pre=(False, False, False)):
    seen = []
    monkeypatch.setattr(trainer, "_pretrain", lambda c: seen.append(_flags()) or "ok")
    _set(pre)
    assert trainer.pretrain(cfg) == "ok"
    assert _flags() == pre, f"флаги после прогона {_flags()}, до -- {pre}"
    return seen[0]


@pytest.mark.parametrize("pre", [(False, False, False), (True, False, False), (False, True, False),
                                 (True, True, True), (False, False, True)])
def test_wiring(monkeypatch, pre):
    assert _inside(_cfg(bf16_branches=True), monkeypatch, pre) == (True, True, True)
    assert _inside(_cfg(bf16_branches=True, cast_wkv_output=True), monkeypatch, pre) == (True, True, True)
    assert _inside(_cfg(cast_wkv_output=True), monkeypatch, pre) == (True, pre[1], pre[2])
    assert _inside(_cfg(), monkeypatch, pre) == pre, "выключенное поле тронуло флаги модуля"


def test_restore_on_error(monkeypatch):
    def boom(c):
        raise RuntimeError("x")
    monkeypatch.setattr(trainer, "_pretrain", boom)
    with pytest.raises(RuntimeError):
        trainer.pretrain(_cfg(bf16_branches=True))
    assert _flags() == (False, False, False)


def test_arch(monkeypatch):
    monkeypatch.setattr(trainer, "_pretrain", lambda c: "ok")
    with pytest.raises(ValueError):
        trainer.pretrain(_cfg(arch="simple", bf16_branches=True))
    assert _flags() == (False, False, False)


# ── 4. семантика в модели ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def model():
    cfg = PretrainConfig(train_data="a", val_data="b", n_layer=4, n_embd=128, vocab_size=512,
                         head_size=64, ctx_len=32, batch_size=2)
    m = init_x070(x070.RWKV7X070(cfg), seed=0)
    rs = np.random.RandomState(1)
    flat = [(k, v + mx.array(rs.normal(size=v.shape).astype(np.float32) * 0.02)) for k, v in tree_flatten(m.parameters())]
    m.update(tree_unflatten(flat))
    m.set_dtype(mx.bfloat16)
    idx = mx.array(rs.randint(1, 512, size=(2, 32)).astype(np.int32))
    return m, idx


def _run(model, flags):
    m, idx = model
    _set(flags)
    stream, tmix = [], []
    orig_b, orig_t = x070.RWKVBlock.__call__, x070.RWKV_Tmix_x070.__call__

    def rec_b(self, *a, **kw):
        out = orig_b(self, *a, **kw)
        stream.append(out[0].dtype)
        return out

    def rec_t(self, *a, **kw):
        out = orig_t(self, *a, **kw)
        tmix.append(out[0].dtype)
        return out
    x070.RWKVBlock.__call__, x070.RWKV_Tmix_x070.__call__ = rec_b, rec_t
    try:
        h = m.body(idx)
        logits = m(idx)
        mx.eval(h, logits)
    finally:
        x070.RWKVBlock.__call__, x070.RWKV_Tmix_x070.__call__ = orig_b, orig_t
        _set((False, False, False))
    return stream, tmix, h, logits


def test_semantics(model):
    s_old, _, h_old, l_old = _run(model, (False, False, False))
    s_bf, _, h_bf, l_bf = _run(model, (True, False, False))
    s_h0, _, _, l_h0 = _run(model, (True, True, False))          # гибрид без GroupNorm над fp32
    s_hy, t_hy, h_hy, l_hy = _run(model, (True, True, True))     # гибрид bf16_branches
    assert s_old[-1] == mx.float32, "прежний путь: ожидалась утечка fp32 в поток"
    assert all(d == mx.bfloat16 for d in s_bf), f"чистый bf16: поток {s_bf}"
    assert all(d == mx.float32 for d in s_hy), f"гибрид: поток {s_hy}"
    assert all(d == mx.bfloat16 for d in t_hy), f"гибрид: выход time-mix {t_hy} (приведение после ln_x не случилось)"
    assert h_hy.dtype == mx.bfloat16, f"гибрид: вход головы {h_hy.dtype}"
    assert mx.isfinite(l_hy.astype(mx.float32)).all().item()
    assert not mx.array_equal(l_hy, l_old).item(), "гибрид не отличается от прежнего пути"
    assert not mx.array_equal(l_hy, l_bf).item(), "гибрид не отличается от чистого bf16"
    assert not mx.array_equal(l_hy, l_h0).item(), "LNX_FP32 не действует: гибрид равен гибриду без него"
