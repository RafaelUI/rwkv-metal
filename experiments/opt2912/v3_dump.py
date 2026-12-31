"""Дамп градиентов текущего обратного ядра v3 по веткам (P 2/4/8, fp32/bf16, w_raw, docs) в npz;
с --cmp REF.npz -- побитная сверка с прежним дампом. python v3_dump.py OUT.npz [--cmp REF.npz]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mlx.core as mx
import check_v4_lib as L
CK = L.CK
out = {}
for P in (4, 2, 8):
    CK.V3_BWD_P = P
    for dt in (mx.float32, mx.bfloat16):
        for w_raw in (True, False):
            for docs in (False, True):
                for (B, T, H) in ((2, 64, 2), (3, 48, 1), (16, 128, 4)):
                    g = L.grads(B, T, H, dt, w_raw, docs)
                    for n, x in enumerate(g):
                        out[f"P{P}_{dt}_{w_raw}_{docs}_{B}x{T}x{H}_{n}"] = np.array(x.astype(mx.float32))
CK.V3_BWD_P = 4
np.savez(sys.argv[1], **out)
if "--cmp" in sys.argv:
    ref = np.load(sys.argv[sys.argv.index("--cmp") + 1])
    bad = [k for k in ref.files if not np.array_equal(ref[k], out[k])]
    print(f"{len(ref.files)} массивов, побитно расходятся: {len(bad)}", bad[:5])
else:
    print("записано", len(out))
