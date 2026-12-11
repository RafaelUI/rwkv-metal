"""Гейт: официальный формат состояния (model/official_state.py).

1. Круг запись -> чтение: fp32 побитно, bf16 -- округление к bf16 (и только оно).
2. Раскладка: шаг рекуррентности по ОФИЦИАЛЬНОЙ формуле (питоновский инференс RWKV-7:
   S = S*w[None,:] + v[:,None]*k[None,:] + (S@a)[:,None]*b[None,:], y = S@r) на
   прочитанном файле = наш wkv7_step с этим состоянием. Отрицательный контроль:
   транспонированное состояние даёт другой результат.
3. Если рядом есть torch (../.venv), torch.load(weights_only=True) читает наш файл
   и получает те же числа.
4. Отказы: сдвиги без allow_drop_shifts, чужой контракт, дыра в слоях.

    python -m pytest -q tests/test_official_state.py
"""
import importlib, os, subprocess, sys, tempfile

import numpy as np
import mlx.core as mx
import pytest

from rwkv_metal.model.official_state import load_official_state, save_official_state
from rwkv_metal.model.state import RWKVState

K = importlib.import_module("rwkv_metal.kernel.wkv7")
L, H, S = 3, 2, 64


def _state(seed=0, shifts=False):
    mx.random.seed(seed)
    wkv = mx.random.normal((L, 1, H, S, S)) * 0.1
    sh = mx.random.normal((L, 1, 1, H * S)) if shifts else mx.zeros((L, 1, 1, H * S))
    return RWKVState(wkv=wkv, tmix_shift=sh, cmix_shift=sh)


def _tmp():
    f = tempfile.NamedTemporaryFile(suffix=".pth", delete=False); f.close()
    return f.name


def test_roundtrip():
    st = _state()
    for dt in ("float32", "bfloat16"):
        p = _tmp()
        try:
            save_official_state(p, st, dtype=dt)
            got = load_official_state(p)
        finally:
            os.unlink(p)
        ref = st.wkv if dt == "float32" else st.wkv.astype(mx.bfloat16).astype(mx.float32)
        assert got.wkv.shape == (L, 1, H, S, S) and got.wkv.dtype == mx.float32
        assert mx.array_equal(got.wkv, ref).item(), dt
        assert mx.abs(got.tmix_shift).max().item() == 0


def _official_step(Sm, r, w, k, v, a, b):
    """numpy, одна голова: официальный питоновский шаг RWKV-7."""
    Sm = Sm * w[None, :] + v[:, None] * k[None, :] + (Sm @ a)[:, None] * b[None, :]
    return Sm @ r, Sm


def test_layout_matches_official_formula():
    st = _state(1)
    p = _tmp()
    try:
        save_official_state(p, st, dtype="float32")
        F = load_official_state(p).wkv[0]                 # [1, H, S, S]
    finally:
        os.unlink(p)
    mx.random.seed(2)
    r, k, v = (mx.random.normal((1, H, S)) for _ in range(3))
    kk = mx.random.normal((1, H, S)); kk = kk / mx.sqrt((kk * kk).sum(-1, keepdims=True))
    a, b = -kk, kk * 0.5
    w = mx.exp(-0.6 * mx.sigmoid(mx.random.normal((1, H, S))))
    y, h = K.wkv7_step(r, w, k, v, a, b, F)
    Fn = np.array(F[0]); ys, hs = [], []
    for hh in range(H):
        yo, So = _official_step(Fn[hh], *(np.array(x[0, hh]) for x in (r, w, k, v, a, b)))
        ys.append(yo); hs.append(So)
    assert np.allclose(np.array(y[0]), np.stack(ys), atol=1e-5)
    assert np.allclose(np.array(h[0]), np.stack(hs), atol=1e-5)
    # отрицательный контроль: транспонированное состояние -- другое
    yt, _ = K.wkv7_step(r, w, k, v, a, b, F.swapaxes(-1, -2))
    assert not np.allclose(np.array(yt[0]), np.stack(ys), atol=1e-3)


def test_torch_reads_our_file():
    torch_py = os.path.join(os.path.dirname(__file__), "..", ".venv", "bin", "python")
    if not os.path.exists(torch_py):
        pytest.skip("нет ../.venv с torch")
    chk = subprocess.run([torch_py, "-c", "import torch"], capture_output=True)
    if chk.returncode != 0:
        pytest.skip("в .venv нет torch")
    st = _state(3)
    p = _tmp(); npy = p + ".npy"
    try:
        save_official_state(p, st, dtype="bfloat16")
        code = (f"import torch, numpy as np; d = torch.load({p!r}, weights_only=True); "
                f"np.save({npy!r}, np.stack([d[f'blocks.{{l}}.att.time_state'].float().numpy() "
                f"for l in range({L})])); print(sorted(d.keys()), d['blocks.0.att.time_state'].dtype)")
        res = subprocess.run([torch_py, "-c", code], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr[-2000:]
        assert "torch.bfloat16" in res.stdout, res.stdout
        got = np.load(npy)
    finally:
        os.unlink(p)
        if os.path.exists(npy):
            os.unlink(npy)
    ref = np.array(st.wkv[:, 0].astype(mx.bfloat16).astype(mx.float32))
    assert np.array_equal(got, ref)


def test_refusals():
    p = _tmp()
    try:
        with pytest.raises(ValueError):
            save_official_state(p, _state(shifts=True))
        save_official_state(p, _state(shifts=True), allow_drop_shifts=True)

        class FakeModel:
            pass
        from rwkv_metal.model import initial_state as I
        orig = I.contract
        I.contract = lambda m: {"n_layer": L + 1, "n_head": H, "head_size": S, "n_embd": H * S}
        try:
            with pytest.raises(ValueError):
                load_official_state(p, FakeModel())
        finally:
            I.contract = orig
    finally:
        os.unlink(p)
    # дыра в слоях: blocks.0 и blocks.2 без blocks.1
    import io, zipfile
    from rwkv_metal.model import official_state as O
    raw = np.zeros((H, S, S), np.float32).tobytes()
    ents = [(f"blocks.{l}.att.time_state", "FloatStorage", str(l), (H, S, S)) for l in (0, 2)]
    p = _tmp()
    try:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
            O._write_aligned(zf, buf, "archive/data.pkl", O._pickle_tensors(ents))
            for l in (0, 2):
                O._write_aligned(zf, buf, f"archive/data/{l}", raw)
        open(p, "wb").write(buf.getvalue())
        with pytest.raises(ValueError):
            load_official_state(p)
    finally:
        os.unlink(p)
