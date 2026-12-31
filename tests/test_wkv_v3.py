"""Гейт: ядра WKV v3 (wkv7_checkpoint.V3 -- строку/столбец состояния делят P потоков)
против прежних (прямое + обратное v2).

Сравниваются выход, конечное состояние и градиенты по r, w, k, v, a, b, h_in:
fp32 и bf16, готовое затухание и сырое (w_raw), упаковка документов (doc_reset),
T с паддингом, обе ветки прямого ядра (малая сетка B*H <= V3_FWD_MAX_TG -- v3, иначе прежнее),
P обратного ядра 2/4/8. Меняется только порядок сложения, поэтому порог fp32 -- 2e-5
относительно максимума величины (v2 против v1 расходились на том же уровне).
Отрицательный контроль: без межпотоковой редукции сравнение обязано падать.

    python -m pytest -q tests/test_wkv_v3.py
"""
import importlib
import mlx.core as mx
import pytest

K = importlib.import_module("rwkv_metal.kernel.wkv7")
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")

D = 64


def _inputs(B, T, H, dtype, w_raw, seed=0):
    mx.random.seed(seed)
    r = mx.random.normal((B, T, H, D)) * 0.5
    k = mx.random.normal((B, T, H, D)) * 0.5
    v = mx.random.normal((B, T, H, D))
    kk = mx.random.normal((B, T, H, D))
    kk = kk / mx.sqrt((kk * kk).sum(-1, keepdims=True) + 1e-12)
    a = -kk
    b = kk * mx.sigmoid(mx.random.normal((B, T, H, D)))
    raw = mx.random.normal((B, T, H, D)) * 3.0 - 2.0
    w = raw if w_raw else K.decay_from_raw(raw)
    h0 = mx.random.normal((B, H, D, D)) * 0.1
    cot = mx.random.normal((B, T, H, D))
    cot_h = mx.random.normal((B, H, D, D)) * 0.1
    xs = [x.astype(dtype) for x in (r, w, k, v, a, b)]
    return xs, h0, cot, cot_h


def _run(v3, xs, h0, cot, cot_h, w_raw, reset=None):
    old = CK.V3
    CK.V3 = v3
    try:
        def f(r, w, k, v, a, b, h):
            if reset is None:
                out, hT = K.wkv7_train_with_state(r, w, k, v, a, b, h, w_raw=w_raw)
            else:
                out, hT = K.wkv7_train_with_state(r, w, k, v, a, b, h, w_raw=w_raw, doc_reset=reset)
            return out, hT
        out, hT = f(*xs, h0)
        def loss(*z):
            o, h = f(*z)
            return (o.astype(mx.float32) * cot).sum() + (h * cot_h).sum()
        g = mx.grad(loss, argnums=tuple(range(7)))(*xs, h0)
        mx.eval(out, hT, g)
        return [out, hT] + list(g)
    finally:
        CK.V3 = old


NAMES = ["out", "h_out", "dr", "dw", "dk", "dv", "da", "db", "dh_in"]


def _rel(x, y):
    x, y = x.astype(mx.float32), y.astype(mx.float32)
    return float(mx.abs(x - y).max() / (mx.abs(y).max() + 1e-30))


CASES = [  # B, T, H -- B*H <= 32: прямое v3; > 32: прежнее прямое
    (2, 64, 2),
    (1, 48, 32),     # T с паддингом до 64, форма 1.5B
    (20, 32, 2),     # B*H = 40: прежнее прямое ядро, обратное v3
]


@pytest.mark.parametrize("w_raw", [False, True])
@pytest.mark.parametrize("B,T,H", CASES)
def test_v3_matches_v2_fp32(B, T, H, w_raw):
    xs, h0, cot, cot_h = _inputs(B, T, H, mx.float32, w_raw)
    ref = _run(False, xs, h0, cot, cot_h, w_raw)
    got = _run(True, xs, h0, cot, cot_h, w_raw)
    errs = {n: _rel(a, b) for n, a, b in zip(NAMES, got, ref)}
    assert max(errs.values()) < 2e-5, errs


@pytest.mark.parametrize("P", [2, 8])
def test_v3_other_P(P):
    old = CK.V3_BWD_P
    CK.V3_BWD_P = P
    try:
        xs, h0, cot, cot_h = _inputs(2, 64, 2, mx.float32, True)
        ref = _run(False, xs, h0, cot, cot_h, True)
        got = _run(True, xs, h0, cot, cot_h, True)
        errs = {n: _rel(a, b) for n, a, b in zip(NAMES, got, ref)}
        assert max(errs.values()) < 2e-5, errs
    finally:
        CK.V3_BWD_P = old


@pytest.mark.parametrize("w_raw", [False, True])
def test_v3_bf16(w_raw):
    # bf16: входы и градиенты в bf16 -- порог по шагу bf16 (2^-8), сравнение с v2 на тех же входах
    xs, h0, cot, cot_h = _inputs(2, 64, 2, mx.bfloat16, w_raw)
    ref = _run(False, xs, h0, cot, cot_h, w_raw)
    got = _run(True, xs, h0, cot, cot_h, w_raw)
    errs = {n: _rel(a, b) for n, a, b in zip(NAMES, got, ref)}
    assert max(errs.values()) < 1e-2, errs


@pytest.mark.parametrize("B,H", [(2, 2), (20, 2)])
def test_v3_docs(B, H):
    T = 64
    xs, h0, cot, cot_h = _inputs(B, T, H, mx.float32, True)
    reset = mx.zeros((B, T // 16), dtype=mx.int32)
    reset[:, 2] = 1          # второй документ с куска 2
    reset[0, 1] = 1          # у строки 0 -- ещё и с куска 1
    ref = _run(False, xs, h0, cot, cot_h, True, reset)
    got = _run(True, xs, h0, cot, cot_h, True, reset)
    errs = {n: _rel(a, b) for n, a, b in zip(NAMES, got, ref)}
    assert max(errs.values()) < 2e-5, errs


def test_v3_mutation_no_reduce_fails():
    """Отрицательный контроль: без simd_shuffle_xor (частичные суммы не сложены) -- расхождение."""
    orig = CK._xor_reduce
    CK._xor_reduce = lambda x, P: ""
    CK._bwd3_cache.clear(); CK._fwd3_cache.clear()
    try:
        xs, h0, cot, cot_h = _inputs(2, 64, 2, mx.float32, True)
        ref = _run(False, xs, h0, cot, cot_h, True)
        got = _run(True, xs, h0, cot, cot_h, True)
        errs = {n: _rel(a, b) for n, a, b in zip(NAMES, got, ref)}
        assert max(errs.values()) > 1e-2, errs
    finally:
        CK._xor_reduce = orig
        CK._bwd3_cache.clear(); CK._fwd3_cache.clear()


def test_v3_mutation_docs_gradient_leaks():
    """Отрицательный контроль упаковки: градиент не обнуляется на границе документа -- расхождение."""
    orig = CK._docs_bwd_v3
    CK._docs_bwd_v3 = lambda: orig().replace("dst[jj] = 0.0f; dstT[jj] = 0.0f;", "")
    CK._bwd3_cache.clear()
    try:
        B, T, H = 2, 64, 2
        xs, h0, cot, cot_h = _inputs(B, T, H, mx.float32, True)
        reset = mx.zeros((B, T // 16), dtype=mx.int32)
        reset[:, 2] = 1
        ref = _run(False, xs, h0, cot, cot_h, True, reset)
        got = _run(True, xs, h0, cot, cot_h, True, reset)
        errs = {n: _rel(a, b) for n, a, b in zip(NAMES, got, ref)}
        assert errs["out"] < 2e-5, errs
        assert max(errs[n] for n in NAMES[2:]) > 1e-3, errs
    finally:
        CK._docs_bwd_v3 = orig
        CK._bwd3_cache.clear()


def test_v3_mutation_wrong_derivative():
    """Отрицательный контроль сырого w: множитель без (1 - s) -- расходится только dw."""
    orig = CK._V3_DW_FACTOR
    CK._V3_DW_FACTOR = orig.replace("(1.0f - wkv_sig(wraw_sh[i]))", "1.0f")
    CK._bwd3_cache.clear()
    try:
        xs, h0, cot, cot_h = _inputs(2, 64, 2, mx.float32, True)
        ref = _run(False, xs, h0, cot, cot_h, True)
        got = _run(True, xs, h0, cot, cot_h, True)
        errs = {n: _rel(a, b) for n, a, b in zip(NAMES, got, ref)}
        assert errs["dw"] > 1e-2, errs
        assert max(v for n, v in errs.items() if n != "dw") < 2e-5, errs
    finally:
        CK._V3_DW_FACTOR = orig
        CK._bwd3_cache.clear()


# ── NATIVE_GRADS (31.12): градиенты r..b сразу в типе примала -- побитно то же, что fp32 + astype ──

def _run_ng(ng, *args):
    old = CK.NATIVE_GRADS
    CK.NATIVE_GRADS = ng
    try:
        return _run(True, *args)
    finally:
        CK.NATIVE_GRADS = old


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("w_raw,docs", [(False, False), (True, False), (True, True)])
def test_native_grads_bitwise(dtype, w_raw, docs):
    B, T, H = 2, 64, 2
    xs, h0, cot, cot_h = _inputs(B, T, H, dtype, w_raw)
    reset = None
    if docs:
        reset = mx.zeros((B, T // 16), dtype=mx.int32)
        reset[:, 2] = 1
    ref = _run_ng(False, xs, h0, cot, cot_h, w_raw, reset)
    got = _run_ng(True, xs, h0, cot, cot_h, w_raw, reset)
    for n, a, b in zip(NAMES, got, ref):
        assert a.dtype == b.dtype, (n, a.dtype, b.dtype)
        assert mx.array_equal(a, b).item(), (n, _rel(a, b))
    assert got[2].dtype == dtype and got[-1].dtype == mx.float32


def test_native_grads_kernel_dtype():
    # с флагом ядро действительно отдаёт тип примала (иначе гейт выше был бы тождеством)
    seen = []
    orig = CK._get_ckpt_bwd_v3
    CK._get_ckpt_bwd_v3 = lambda *a, **kw: (seen.append(a[5] if len(a) > 5 else kw.get("gdtype")), orig(*a, **kw))[1]
    try:
        xs, h0, cot, cot_h = _inputs(2, 64, 2, mx.bfloat16, True)
        _run_ng(True, xs, h0, cot, cot_h, True)
        _run_ng(False, xs, h0, cot, cot_h, True)
        xs32, *_ = _inputs(2, 64, 2, mx.float32, True)
        _run_ng(True, xs32, h0, cot, cot_h, True)
    finally:
        CK._get_ckpt_bwd_v3 = orig
    assert seen == [mx.bfloat16, mx.float32, mx.float32], seen


def test_native_grads_mutation_wrong_cast_fails():
    # отрицательный контроль: значение приводится к bf16 через half -- другое округление,
    # побитная сверка обязана упасть
    orig_mk = CK.mx.fast.metal_kernel

    def mk(**kw):
        if kw["name"].startswith("wkv7_ckpt_bwd3") and kw["name"].endswith("_gbfloat16_t"):
            kw["source"] = kw["source"].replace("(wkv_gout_t)", "(wkv_gout_t)(half)")
            kw["name"] += "_mut"
        return orig_mk(**kw)
    CK.mx.fast.metal_kernel = mk
    CK._bwd3_cache.clear()
    try:
        xs, h0, cot, cot_h = _inputs(2, 64, 2, mx.bfloat16, True)
        ref = _run_ng(False, xs, h0, cot, cot_h, True)
        got = _run_ng(True, xs, h0, cot, cot_h, True)
        same = all(mx.array_equal(a, b).item() for a, b in zip(got, ref))
    finally:
        CK.mx.fast.metal_kernel = orig_mk
        CK._bwd3_cache.clear()
    assert not same, "мутация приведения не поймана"
