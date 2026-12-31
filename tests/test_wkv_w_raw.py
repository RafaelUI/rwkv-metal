"""Гейт: затухание w внутри ядра WKV (w_raw / rwkv7_x070.W_IN_KERNEL) и входы ядра
в собственном типе (wkv7_checkpoint.NATIVE_INPUTS).

1. Ядро с сырым w против эталона «w = exp(-e^-0.5 * sigmoid(raw)) операциями MLX в fp32
   + прежнее ядро»: выход, конечное состояние и градиенты по r, raw, k, v, a, b, h_in.
   Оба обратных ядра (v2 по умолчанию и v1), T кратное 16 и с паддингом, fp32 и bf16.
2. NATIVE_INPUTS: bf16-входы без fp32-копий дают ПОБИТНО те же выход и градиенты.
3. Модель x070: W_IN_KERNEL против W_FP32 -- лосс и градиенты; tmix с маской паддинга
   и шаг T == 1 с состоянием.
Отрицательный контроль: в bf16 путь с округлением w (W_FP32=False) обязан отличаться.
Мутации: неверная производная (без s*(1-s)) и неверная константа в формуле затухания
обязаны ронять сравнение.

    python -m pytest -q tests/test_wkv_w_raw.py
"""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

import importlib

# пакет kernel экспортирует функцию wkv7 под тем же именем, что и модуль
K = importlib.import_module("rwkv_metal.kernel.wkv7")
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")
import rwkv_metal.model.rwkv7_x070 as X

H, D = 2, 64


def _inputs(B, T, dtype, seed=0):
    mx.random.seed(seed)
    r = mx.random.normal((B, T, H, D)) * 0.5
    k = mx.random.normal((B, T, H, D)) * 0.5
    v = mx.random.normal((B, T, H, D))
    kk = mx.random.normal((B, T, H, D))
    kk = kk / mx.sqrt((kk * kk).sum(-1, keepdims=True) + 1e-12)
    a = -kk
    b = kk * mx.sigmoid(mx.random.normal((B, T, H, D)))
    # сырое затухание: от быстрых каналов (w ~ 0.55) до медленных (w -> 1)
    raw = mx.random.normal((B, T, H, D)) * 3.0 - 2.0
    h0 = mx.random.normal((B, H, D, D)) * 0.1
    xs = [x.astype(dtype) for x in (r, raw, k, v, a, b)]
    return xs, h0


def _cot(B, T, seed=1):
    mx.random.seed(seed)
    return mx.random.normal((B, T, H, D)), mx.random.normal((B, H, D, D))


def _run(xs, h0, raw_in_kernel, gy, gh):
    def f(r, w, k, v, a, b, h):
        if raw_in_kernel:
            out, hT = K.wkv7_train_with_state(r, w, k, v, a, b, h, w_raw=True)
        else:
            out, hT = K.wkv7_train_with_state(r, K.decay_from_raw(w), k, v, a, b, h)
        return (out * gy).sum() + (hT * gh).sum(), out, hT

    def loss(*args):
        return f(*args)[0]

    _, out, hT = f(*xs, h0)
    grads = mx.grad(loss, argnums=tuple(range(7)))(*xs, h0)
    mx.eval(out, hT, grads)
    return out, hT, grads


def _rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.abs(a - b).max() / (mx.abs(b).max() + 1e-30)).item()


def _compare(B, T, dtype, tol_fwd, tol_grad):
    xs, h0 = _inputs(B, T, dtype)
    gy, gh = _cot(B, T)
    o1, h1, g1 = _run(xs, h0, True, gy, gh)
    o0, h0r, g0 = _run(xs, h0, False, gy, gh)
    errs = {"out": _rel(o1, o0), "h": _rel(h1, h0r)}
    for name, a, b in zip("r raw k v a b h_in".split(), g1, g0):
        errs["d" + name] = _rel(a, b)
    bad = {k: e for k, e in errs.items()
           if e > (tol_fwd if k in ("out", "h") else tol_grad)}
    return errs, bad


def test_kernel_raw_matches_mlx_decay_fp32():
    for v2 in (True, False):
        CK.BWD_V2 = v2
        try:
            for T in (48, 40):            # 40 -- паддинг до 48 сырым W_RAW_PAD
                errs, bad = _compare(2, T, mx.float32, 1e-6, 2e-5)
                assert not bad, (v2, T, errs)
        finally:
            CK.BWD_V2 = True


def test_kernel_raw_matches_bf16():
    errs, bad = _compare(2, 64, mx.bfloat16, 1e-6, 2e-2)
    assert not bad, errs


def _clear_kernel_caches():
    for c in (CK._fwd_cache, CK._bwd_cache, CK._bwd2_cache, CK._fwd3_cache, CK._bwd3_cache,
              K._ckpt_cache, K._ckpt_state_cache):
        c.clear()


def test_mutation_wrong_derivative_is_caught():
    # мутирует загрузку w обратных ядер v1/v2; у v3 -- своя (_V3_DW_FACTOR, tests/test_wkv_v3.py)
    old_v3 = CK.V3
    CK.V3 = False
    saved = CK._W_RAW_LOAD
    CK._W_RAW_LOAD = saved.replace("(_s * (1.0f - _s))", "_s")
    _clear_kernel_caches()
    try:
        errs, bad = _compare(2, 48, mx.float32, 1e-6, 2e-5)
        assert "draw" in bad, errs           # только градиент по сырому значению
        assert errs["out"] <= 1e-6, errs
    finally:
        CK._W_RAW_LOAD = saved
        CK.V3 = old_v3
        _clear_kernel_caches()


def test_mutation_wrong_decay_constant_is_caught():
    saved = CK._W_HELPERS
    CK._W_HELPERS = saved.replace("-0.606531f", "-0.6f")
    _clear_kernel_caches()
    try:
        errs, bad = _compare(2, 48, mx.float32, 1e-6, 2e-5)
        assert "out" in bad, errs
    finally:
        CK._W_HELPERS = saved
        _clear_kernel_caches()


def test_native_inputs_bitwise():
    for raw_in_kernel in (False, True):
        xs, h0 = _inputs(2, 48, mx.bfloat16)
        if not raw_in_kernel:            # прежний путь: готовый w в типе модели
            xs[1] = K.decay_from_raw(xs[1]).astype(mx.bfloat16)
        gy, gh = _cot(2, 48)

        def run():
            def loss(r, w, k, v, a, b, h):
                out, hT = K.wkv7_train_with_state(r, w, k, v, a, b, h, w_raw=raw_in_kernel)
                return (out * gy).sum() + (hT * gh).sum()
            out, hT = K.wkv7_train_with_state(*xs, h0, w_raw=raw_in_kernel)
            g = mx.grad(loss, argnums=tuple(range(7)))(*xs, h0)
            mx.eval(out, hT, g)
            return [out, hT] + list(g)

        CK.NATIVE_INPUTS = False
        ref = run()
        CK.NATIVE_INPUTS = True
        try:
            got = run()
        finally:
            CK.NATIVE_INPUTS = False
        for i, (a, b) in enumerate(zip(got, ref)):
            assert a.dtype == b.dtype, (raw_in_kernel, i, a.dtype, b.dtype)
            assert mx.array_equal(a, b).item(), (raw_in_kernel, i, _rel(a, b))


# ── уровень модели ────────────────────────────────────────────────────────

def _model(dtype):
    from rwkv_metal.pretrain.config import PretrainConfig
    from rwkv_metal.model.x070_init import init_x070
    cfg = PretrainConfig(n_layer=2, n_embd=128, vocab_size=1000, head_size=64, resume=False)
    mx.random.seed(0)
    m = init_x070(X.RWKV7X070(cfg), seed=0)
    # init x070 обнуляет o_proj: tmix (и с ним w) не влияли бы на выход. Шум на все
    # веса делает затухание наблюдаемым.
    from mlx.utils import tree_map
    m.update(tree_map(lambda p: p + 0.05 * mx.random.normal(p.shape), m.parameters()))
    m.set_dtype(dtype)
    return m


def _loss_grads(m, x, y, in_kernel, fp32):
    saved = X.W_IN_KERNEL, X.W_FP32
    X.W_IN_KERNEL, X.W_FP32 = in_kernel, fp32
    try:
        l, g = nn.value_and_grad(m, lambda a, b: m.loss(a, b).astype(mx.float32))(x, y)
        mx.eval(l, g)
    finally:
        X.W_IN_KERNEL, X.W_FP32 = saved
    return l.item(), dict(tree_flatten(g))


def test_model_in_kernel_matches_w_fp32():
    for dtype, tl, tg in (("float32", 1e-6, 1e-4), ("bfloat16", 2e-3, 3e-2)):
        m = _model(dtype)
        mx.random.seed(3)
        x = mx.random.randint(0, 1000, (2, 80))
        y = mx.random.randint(0, 1000, (2, 80))
        l1, g1 = _loss_grads(m, x, y, True, False)
        l0, g0 = _loss_grads(m, x, y, False, True)
        assert abs(l1 - l0) <= tl * max(1.0, abs(l0)), (dtype, l1, l0)
        worst = max(_rel(g1[k], g0[k]) for k in g0)
        assert worst <= tg, (dtype, worst)
        if dtype == "bfloat16":
            # отрицательный контроль: округление w к bf16 -- другие логиты (лосс в bf16
            # слишком груб, чтобы это показать), тогда как W_IN_KERNEL и W_FP32 совпадают
            def logits(in_kernel, fp32):
                saved = X.W_IN_KERNEL, X.W_FP32
                X.W_IN_KERNEL, X.W_FP32 = in_kernel, fp32
                try:
                    out = m(x).astype(mx.float32); mx.eval(out); return out
                finally:
                    X.W_IN_KERNEL, X.W_FP32 = saved
            lk, lf, lr = logits(True, False), logits(False, True), logits(False, False)
            assert _rel(lk, lf) < 1e-2, _rel(lk, lf)
            assert _rel(lr, lf) > 10 * _rel(lk, lf), (_rel(lr, lf), _rel(lk, lf))


def test_tmix_mask_and_step():
    m = _model("float32")
    tm = m.blocks[1].tmix
    mx.random.seed(5)
    B, T, Dm = 2, 32, 128
    x = mx.random.normal((B, T, Dm))
    vf = mx.random.normal((B, T, 2, 64))
    mask = mx.array([[1] * T, [1] * 20 + [0] * (T - 20)], dtype=mx.float32)
    h_in = mx.random.normal((B, 2, 64, 64)) * 0.1

    def run(in_kernel, **kw):
        saved = X.W_IN_KERNEL, X.W_FP32
        X.W_IN_KERNEL, X.W_FP32 = in_kernel, not in_kernel
        try:
            res = tm(x if "xx" not in kw else kw.pop("xx"), vf if "vv" not in kw else kw.pop("vv"),
                     return_state=True, **kw)
            mx.eval(res)
            return res
        finally:
            X.W_IN_KERNEL, X.W_FP32 = saved

    y1, _, h1 = run(True, mask=mask, h_in=h_in)
    y0, _, h0 = run(False, mask=mask, h_in=h_in)
    assert _rel(y1, y0) < 1e-5 and _rel(h1, h0) < 1e-5, (_rel(y1, y0), _rel(h1, h0))
    # на паддинге состояние замирает: строка 1 = её префикс из 20 токенов без маски
    yp, _, hp = run(True, xx=x[1:2, :20], vv=vf[1:2, :20], h_in=h_in[1:2])
    assert _rel(h1[1:2], hp) < 1e-5, _rel(h1[1:2], hp)
    # шаг T == 1 (wkv7_step)
    s1 = run(True, xx=x[:, :1], vv=vf[:, :1], h_in=h_in)
    s0 = run(False, xx=x[:, :1], vv=vf[:, :1], h_in=h_in)
    assert _rel(s1[0], s0[0]) < 1e-6 and _rel(s1[2], s0[2]) < 1e-6
