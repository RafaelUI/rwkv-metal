"""Смоук публичного API на реальных моделях, ядро WKV v3 против v2 в одном процессе (флаг -- на вызов).
1. Генерация (README/docs/inference.md): свёртка промпта в состояние + жадный декод, 1.5B .rwkvq и 0.4B .pth;
   логиты префилла v3 против v2, совпадение токенов, продолжение из состояния == сплошной проход.
2. Embedder (0.4B embed .pth): косинусы перефраз > чужих, v3 против v2.
3. Reranker (0.1B + голова из чекпоинта): rank и rank_indexed, v3 против v2.
python api_smoke.py"""
import os, importlib, json
import numpy as np
import mlx.core as mx
import rwkv_metal as rk
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")
E = os.path.expanduser
tok = rk.WorldTokenizer()
fails = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
    if not cond:
        fails.append(msg)


def gen(model, prompt, n=40):
    ids = tok.encode(prompt)
    h, st = model.body(mx.array(ids)[None, :], return_state=True)
    lg = model.head(h[:, -1]).astype(mx.float32); mx.eval(lg)
    first = lg
    out = []
    for _ in range(n):
        t = int(mx.argmax(lg[0]).item()); out.append(t)
        if t == 0: break
        h, st = model.body(mx.array([[t]]), state=st, return_state=True)
        lg = model.head(h[:, -1]).astype(mx.float32)
    return out, first


def rel(a, b):
    return float(mx.abs(a - b).max() / (mx.abs(b).max() + 1e-12))


PROMPTS = ["User: Кто написал роман «Война и мир»?\n\nAssistant:",
           "User: Explain in one sentence why the sky is blue.\n\nAssistant:"]
for name, path in ([] if os.environ.get("SKIP_GEN") else (("1.5B .rwkvq", "~/Develop/tests/rwkv7-g1l-1.5b-ctx34304.rwkvq"),
                   ("0.4B .pth", "~/Develop/WKV-kvant/rwkv7-g1d-0.4b-20260210-ctx8192.pth"))):
    print(f"== генерация, {name}", flush=True)
    model, cfg = rk.load_pretrained(E(path))
    for pr in PROMPTS:
        CK.V3 = True;  t3, l3 = gen(model, pr)
        CK.V3 = False; t2, l2 = gen(model, pr)
        CK.V3 = True
        same = sum(a == b for a, b in zip(t3, t2))
        print("   ", repr(tok.decode(t3))[:160])
        check(rel(l3, l2) < 1e-2, f"логиты префилла v3/v2: отн. {rel(l3, l2):.1e}")
        check(same >= min(len(t3), len(t2)) - 2 or same >= 30, f"токены v3/v2 совпали {same}/{len(t3)}")
    # продолжение из состояния == сплошной проход (v3)
    ids = tok.encode(PROMPTS[0] + " Лев Толстой написал этот роман в 1860-х годах.")
    x = mx.array(ids)[None, :]
    full = model.head(model.body(x)).astype(mx.float32)
    k = len(ids) // 2 + 3      # не на границе куска 16
    h1, st = model.body(x[:, :k], return_state=True)
    h2, _ = model.body(x[:, k:], state=st, return_state=True)
    cont = model.head(mx.concatenate([h1, h2], axis=1)).astype(mx.float32)
    check(rel(cont, full) < 2e-2, f"продолжение из состояния == сплошной проход: отн. {rel(cont, full):.1e}")
    del model; mx.clear_cache()

print("== Embedder, 0.4B g1d (как в docs/embedding.md)", flush=True)
from rwkv_metal.embedding import Embedder, cosine_similarity_matrix
model, cfg = rk.load_pretrained(E("~/Develop/WKV-kvant/rwkv7-g1d-0.4b-20260210-ctx8192.pth"))
texts = ["Кошка сидит у окна.", "У окна устроилась кошка.", "Акции компании упали на три процента."]
res = {}
for v3 in (True, False):
    CK.V3 = v3
    emb = Embedder(model, tok)
    res[v3] = np.array(emb(texts).astype(mx.float32))
CK.V3 = True
S = res[True] @ res[True].T
print("    косинусы:", np.round(S, 3).tolist())
check(S[0, 1] > S[0, 2] and S[0, 1] > S[1, 2], "перефраз ближе чужого")
check(float(np.abs(res[True] - res[False]).max()) < 1e-2, f"векторы v3/v2: макс. {np.abs(res[True]-res[False]).max():.1e}")
del model; mx.clear_cache()

print("== Reranker, 0.1B + голова", flush=True)
from rwkv_metal.reranker import Reranker, RerankerInference
base, _ = rk.load_pretrained(E("~/Develop/SwiftRWKV/.testdata/RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth"))
head = "reranker_head.safetensors"
rr_model = Reranker.from_head(base, head)
rr = RerankerInference.from_checkpoint(rr_model, tok, head)
docs = ["Bees survive winter by clustering together and shivering to generate heat.",
        "The stock market closed higher on Friday after strong earnings.",
        "In cold months honey bees form a winter cluster around the queen.",
        "A recipe for tomato soup with basil and garlic."]
q = "how do bees overwinter?"
sc = {}
for v3 in (True, False):
    CK.V3 = v3
    sc[v3] = np.array(rr.score(q, docs))
    idx = rr.build_index(docs)
    sc[(v3, "idx")] = np.array(rr.score_indexed(q, idx))
CK.V3 = True
print("    скоры v3:", np.round(sc[True], 3).tolist(), " индекс:", np.round(sc[(True, 'idx')], 3).tolist())
top2 = set(np.argsort(-sc[True])[:2].tolist())
check(top2 == {0, 2}, f"два документа про пчёл -- в топ-2: {sorted(top2)}")
check(float(np.abs(sc[True] - sc[False]).max()) < 2e-2, f"скоры v3/v2: макс. {np.abs(sc[True]-sc[False]).max():.1e}")
check(float(np.abs(sc[True] - sc[(True, 'idx')]).max()) < 2e-2, f"rank_indexed == rank: макс. {np.abs(sc[True]-sc[(True,'idx')]).max():.1e}")
print("API_SMOKE", "OK" if not fails else f"FAIL {fails}", flush=True)
