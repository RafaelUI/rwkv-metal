"""Гейт: упаковка документов на уровне модели x070 (pretrain/packing.py, doc_start).

Упакованный батч (несколько документов в строке, сброс WKV и сдвигов на начале
документа, паддинг кусков маской, вес лосса 0 на паддинге) обязан дать тот же лосс
и те же градиенты, что сумма прогонов каждого документа отдельно:
  * nn.value_and_grad по всей модели (fp32), с grad_checkpoint и без;
  * LoRA, обратный проход по блокам (lora/sequential.py) -- с весами лосса;
  * подключённое начальное состояние (state0): каждый документ стартует с него;
  * прежний путь без W_IN_KERNEL (умолчание с 0.5.0 -- с ним).
Отрицательный контроль: без doc_start (только маска) -- другие градиенты.

Допуск градиентов 1e-3 (отн. к max|g| параметра) -- по замеренному полу: обычный
батч с правым паддингом (по документу на строку) отличается от отдельных прогонов на
3.0e-4 (порядок сложения в матмулах градиента весов), упаковка от него -- на 5.5e-5;
логиты на реальных позициях -- 4e-7. Отрицательный контроль -- > 1e-2.

    python -m pytest -q tests/test_pack_model.py
"""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

import rwkv_metal.model.rwkv7_x070 as X
from rwkv_metal.pretrain.packing import pack_documents
from rwkv_metal.pretrain.config import PretrainConfig
from rwkv_metal.model.x070_init import init_x070

V = 300
GTOL = 1e-3
LENS = [41, 17, 70, 9, 33, 50]   # длины документов (токенов)
T = 96


def _model(seed=0):
    cfg = PretrainConfig(n_layer=2, n_embd=128, vocab_size=V, head_size=64, resume=False)
    mx.random.seed(seed)
    m = init_x070(X.RWKV7X070(cfg), seed=seed)
    m.update(tree_map(lambda p: p + 0.05 * mx.random.normal(p.shape), m.parameters()))
    m.set_dtype("float32")
    return m


def _docs(seed=1):
    mx.random.seed(seed)
    return [mx.random.randint(0, V, (n,)).tolist() for n in LENS]


def _rel(a, b):
    return (mx.abs(a - b).max() / (mx.abs(b).max() + 1e-30)).item()


def _grads_rel(g1, g0):
    g1, g0 = dict(tree_flatten(g1)), dict(tree_flatten(g0))
    assert g1.keys() == g0.keys()
    return max(_rel(g1[k], g0[k]) for k in g0)


def _separate(m, docs):
    """Средний CE по всем целям всех документов, документы -- по одному."""
    total = sum(len(d) - 1 for d in docs)

    def f(mm):
        acc = mx.array(0.0)
        for d in docs:
            x = mx.array(d[:-1])[None]; y = mx.array(d[1:])[None]
            lg = mm(x)
            acc = acc + nn.losses.cross_entropy(lg[0], y[0], reduction="sum")
        return acc / total
    l, g = nn.value_and_grad(m, f)(m)
    mx.eval(l, g)
    return l.item(), g


def _packed(m, pb, use_start=True):
    ds = pb.doc_start if use_start else None
    l, g = nn.value_and_grad(m, lambda mm: mm.loss(pb.x, pb.y, weights=pb.weights,
                                                   mask=pb.mask, doc_start=ds))(m)
    mx.eval(l, g)
    return l.item(), g


def test_packing_layout():
    pb = pack_documents(_docs(), T)
    assert pb.x.shape[1] == T and pb.real_tokens == sum(n - 1 for n in LENS)
    for r, s, n in pb.spans:
        assert s % 16 == 0 and s + n <= T


def test_packed_full_model_matches_separate():
    docs = _docs()
    pb = pack_documents(docs, T)
    m = _model()
    l0, g0 = _separate(m, docs)
    for ckpt in (False, True):
        m._grad_ckpt = ckpt
        l1, g1 = _packed(m, pb)
        assert abs(l1 - l0) < 1e-5, (ckpt, l1, l0)
        assert _grads_rel(g1, g0) < GTOL, (ckpt, _grads_rel(g1, g0))
    m._grad_ckpt = False
    # отрицательный контроль: без сброса на границах документов
    ln, gn = _packed(m, pb, use_start=False)
    assert abs(ln - l0) > 1e-4 and _grads_rel(gn, g0) > 1e-2, (ln, l0)


def test_packed_rounded_w():
    docs = _docs()
    pb = pack_documents(docs, T)
    m = _model()
    saved_wk = X.W_IN_KERNEL
    X.W_IN_KERNEL = False     # прежний путь (w округляется к типу модели)
    try:
        l0, g0 = _separate(m, docs)
        l1, g1 = _packed(m, pb)
    finally:
        X.W_IN_KERNEL = saved_wk
    assert abs(l1 - l0) < 1e-5 and _grads_rel(g1, g0) < GTOL, (l1, l0, _grads_rel(g1, g0))


def test_packed_lora_sequential_with_weights():
    import rwkv_metal as rk
    from rwkv_metal.lora import sequential as seq
    docs = _docs()
    # веса: первая треть целей каждого документа -- 0 (как промпт в SFT)
    wts = [[0.0 if i < (len(d) - 1) // 3 else 1.0 for i in range(len(d) - 1)] for d in docs]
    pb = pack_documents(docs, T, weights=wts)
    m = _model()
    mx.random.seed(7)
    m, _ = rk.add_lora(m, rank=4, alpha=8.0)
    # LoRA B -- не ноль, иначе градиент по A тождественно 0
    m.update(tree_map(lambda p: p + 0.01 * mx.random.normal(p.shape), m.trainable_parameters()))
    l1, g1 = seq.value_and_grad(m, pb.x, pb.y, loss_chunk=40, weights=pb.weights,
                                mask=pb.mask, doc_start=pb.doc_start)
    mx.eval(l1, g1)
    tot = sum(sum(w) for w in wts)

    def f(mm):
        acc = mx.array(0.0)
        for d, w in zip(docs, wts):
            x = mx.array(d[:-1])[None]; y = mx.array(d[1:])[None]
            ce = nn.losses.cross_entropy(mm(x)[0], y[0], reduction="none")
            acc = acc + (ce * mx.array(w)).sum()
        return acc / tot
    l0, g0 = nn.value_and_grad(m, f)(m)
    mx.eval(l0, g0)
    assert abs(l1.item() - l0.item()) < 1e-5, (l1.item(), l0.item())
    assert _grads_rel(g1, g0) < GTOL, _grads_rel(g1, g0)


def test_packed_with_attached_state():
    from rwkv_metal.model.initial_state import prepare_state_tuning, attached_state
    docs = _docs()
    pb = pack_documents(docs, T)
    m = _model()
    prepare_state_tuning(m, train=("wkv", "tmix_shift", "cmix_shift"))
    # состояние -- не ноль: иначе сброс к нему не отличить от сброса к нулям
    m.update(tree_map(lambda p: p + 0.05 * mx.random.normal(p.shape), m.trainable_parameters()))
    l0, g0 = _separate(m, docs)
    l1, g1 = _packed(m, pb)
    assert abs(l1 - l0) < 1e-5, (l1, l0)
    assert _grads_rel(g1, g0) < GTOL, _grads_rel(g1, g0)


def test_negative_weights_unlikelihood():
    """w < 0 -- |w| * p(цели): модель и путь по блокам считают одно и то же, и шаг
    градиента понижает вероятность цели с отрицательным весом."""
    import rwkv_metal as rk
    from rwkv_metal.lora import sequential as seq
    m = _model()
    mx.random.seed(7)
    m, _ = rk.add_lora(m, rank=4, alpha=8.0)
    m.update(tree_map(lambda p: p + 0.01 * mx.random.normal(p.shape), m.trainable_parameters()))
    mx.random.seed(9)
    x = mx.random.randint(0, V, (2, 48)); y = mx.random.randint(0, V, (2, 48))
    w = mx.where(mx.random.uniform(shape=(2, 48)) > 0.5, 1.0, -2.0)
    l0, g0 = nn.value_and_grad(m, lambda mm: mm.loss(x, y, weights=w))(m)
    l1, g1 = seq.value_and_grad(m, x, y, 40, weights=w)
    mx.eval(l0, g0, l1, g1)
    assert abs(l1.item() - l0.item()) < 1e-5, (l1.item(), l0.item())
    assert _grads_rel(g1, g0) < GTOL, _grads_rel(g1, g0)
    # шаг SGD: средняя p(цели) на отрицательных позициях падает
    neg = (w < 0)

    def p_neg(mm):
        lp = mm(x) - mx.logsumexp(mm(x), axis=-1, keepdims=True)
        pt = mx.exp(mx.take_along_axis(lp, y[..., None], axis=-1)[..., 0])
        return (pt * neg).sum().item() / neg.sum().item()
    before = p_neg(m)
    from mlx.utils import tree_flatten, tree_unflatten
    tp = dict(tree_flatten(m.trainable_parameters()))
    gg = dict(tree_flatten(g0))
    m.update(tree_unflatten([(k, tp[k] - 0.5 * gg[k]) for k in tp]))
    assert p_neg(m) < before, (p_neg(m), before)
