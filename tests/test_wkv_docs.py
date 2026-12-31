"""Гейт: упаковка документов в строку в ядре WKV (doc_reset, wkv7_checkpoint docs=True).

Строка из нескольких документов, каждый выровнен на кусок 16 (хвост -- нейтральный
паддинг: w = 1, k = b = 0), с флагом сброса в начале каждого документа, обязана дать
то же, что отдельные прогоны каждого документа с тем же начальным состоянием:
выходы на реальных токенах, градиенты по r, w, k, v, a, b на них, dh_in (сумма по
документам строки) и конечное состояние строки (= конец последнего документа).
Оба обратных ядра, w готовый и сырой (w_raw).
Отрицательный контроль: без флагов сброса строка -- не отдельные документы.
Мутация: обратное ядро, не обнуляющее градиент на границе, обязано упасть.

    python -m pytest -q tests/test_wkv_docs.py
"""
import importlib

import mlx.core as mx

K = importlib.import_module("rwkv_metal.kernel.wkv7")
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")

H, D, C = 2, 64, 16
# строки: длины документов (реальные токены); каждый занимает ceil(len/16)*16
ROWS = [[37, 48, 5], [96], [16, 23, 40]]


def _layout():
    T = max(sum(-(-n // C) * C for n in row) for row in ROWS)
    spans = []           # (строка, начало, длина)
    for b, row in enumerate(ROWS):
        at = 0
        for n in row:
            spans.append((b, at, n))
            at += -(-n // C) * C
    return T, spans


def _data(seed, raw):
    T, spans = _layout()
    B = len(ROWS)
    mx.random.seed(seed)
    r = mx.random.normal((B, T, H, D)) * 0.5
    k = mx.random.normal((B, T, H, D)) * 0.5
    v = mx.random.normal((B, T, H, D))
    kk = mx.random.normal((B, T, H, D))
    kk = kk / mx.sqrt((kk * kk).sum(-1, keepdims=True) + 1e-12)
    a = -kk
    b = kk * mx.sigmoid(mx.random.normal((B, T, H, D)))
    wr = mx.random.normal((B, T, H, D)) * 3.0 - 2.0
    w = wr if raw else K.decay_from_raw(wr)
    real = mx.zeros((B, T))
    for (bi, s, n) in spans:
        real[bi, s:s + n] = 1.0
    m = real[:, :, None, None]
    pad_w = CK.W_RAW_PAD if raw else 1.0
    w = mx.where(m > 0, w, pad_w)
    k, b = k * m, b * m
    reset = mx.zeros((B, T // C), dtype=mx.int32)
    for (bi, s, n) in spans:
        reset[bi, s // C] = 1
    h0 = mx.random.normal((B, H, D, D)) * 0.1
    gy = mx.random.normal((B, T, H, D)) * m          # котангент только на реальных токенах
    gh = mx.random.normal((B, H, D, D))
    return (r, w, k, v, a, b), h0, reset, gy, gh, spans, T


def _packed(xs, h0, reset, gy, gh, raw):
    def loss(r, w, k, v, a, b, h):
        out, hT = K.wkv7_train_with_state(r, w, k, v, a, b, h, w_raw=raw, doc_reset=reset)
        return (out * gy).sum() + (hT * gh).sum()
    out, hT = K.wkv7_train_with_state(*xs, h0, w_raw=raw, doc_reset=reset)
    g = mx.grad(loss, argnums=tuple(range(7)))(*xs, h0)
    mx.eval(out, hT, g)
    return out, hT, g


def _separate(xs, h0, gy, gh, spans, T, raw):
    """Каждый документ -- свой прогон без упаковки (с h0 своей строки)."""
    B = h0.shape[0]
    out = mx.zeros((B, T, H, D))
    grads = [mx.zeros_like(x) for x in xs]
    dh0 = mx.zeros_like(h0)
    hT = [None] * B
    last = {}
    for (bi, s, n) in spans:
        last[bi] = (s, n)
    for (bi, s, n) in spans:
        sl = [x[bi:bi + 1, s:s + n] for x in xs]
        is_last = last[bi] == (s, n)
        gyd = gy[bi:bi + 1, s:s + n]
        ghd = gh[bi:bi + 1] if is_last else mx.zeros_like(gh[bi:bi + 1])

        def loss(r, w, k, v, a, b, h):
            o, ht = K.wkv7_train_with_state(r, w, k, v, a, b, h, w_raw=raw)
            return (o * gyd).sum() + (ht * ghd).sum()
        o, ht = K.wkv7_train_with_state(*sl, h0[bi:bi + 1], w_raw=raw)
        g = mx.grad(loss, argnums=tuple(range(7)))(*sl, h0[bi:bi + 1])
        out[bi:bi + 1, s:s + n] = o
        for i in range(6):
            grads[i][bi:bi + 1, s:s + n] = g[i]
        dh0[bi:bi + 1] = dh0[bi:bi + 1] + g[6]
        if is_last:
            hT[bi] = ht
    hT = mx.concatenate(hT, axis=0)
    mx.eval(out, grads, dh0, hT)
    return out, hT, grads + [dh0]


def _rel(a, b):
    return (mx.abs(a - b).max() / (mx.abs(b).max() + 1e-30)).item()


def _errors(raw, reset_override=None):
    xs, h0, reset, gy, gh, spans, T = _data(0, raw)
    if reset_override is not None:
        reset = reset_override(reset)
    po, ph, pg = _packed(xs, h0, reset, gy, gh, raw)
    so, sh, sg = _separate(xs, h0, gy, gh, spans, T, raw)
    real = mx.zeros(po.shape[:2])
    for (bi, s, n) in spans:
        real[bi, s:s + n] = 1.0
    m = real[:, :, None, None]
    e = {"out": _rel(po * m, so), "h_out": _rel(ph, sh)}
    for name, a, b in zip("r w k v a b".split(), pg[:6], sg[:6]):
        e["d" + name] = _rel(a * m, b)
    e["dh_in"] = _rel(pg[6], sg[6])
    return e


TOL = 1e-5


def test_packed_equals_separate():
    for v2 in (True, False):
        CK.BWD_V2 = v2
        try:
            for raw in (False, True):
                e = _errors(raw)
                assert max(e.values()) < TOL, (v2, raw, e)
        finally:
            CK.BWD_V2 = True


def test_negative_control_without_reset():
    e = _errors(False, reset_override=lambda r: mx.zeros_like(r))
    assert e["out"] > 1e-3 and e["dh_in"] > 1e-3, e


def test_mutation_gradient_leaks_across_documents():
    # мутация правит обратные ядра v1/v2 (_docs_bwd); у v3 -- своя (tests/test_wkv_v3.py)
    old_v3 = CK.V3
    CK.V3 = False
    orig = CK._docs_bwd

    def leaky(src, row, base, idx):
        return orig(src, row, base, idx).replace(f"{row}[{idx}] = 0.0f;", "").replace(
            " dstT[j] = 0.0f;", "")
    CK._docs_bwd = leaky
    for c in (CK._bwd_cache, CK._bwd2_cache, K._ckpt_state_cache):
        c.clear()
    try:
        e = _errors(False)
        assert e["out"] < TOL, e                 # прямой проход не тронут
        assert e["dh_in"] > 1e-3 or max(e["d" + n] for n in "rwkvab") > 1e-3, e
    finally:
        CK._docs_bwd = orig
        CK.V3 = old_v3
        for c in (CK._bwd_cache, CK._bwd2_cache, K._ckpt_state_cache):
            c.clear()
