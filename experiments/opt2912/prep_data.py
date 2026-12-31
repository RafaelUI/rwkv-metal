"""Корпус для A/B pretrain: russian_literature (произведения -> обучение/отложенные),
World-токенизатор, словарь сжат до 16384 самых частых токенов обучающей части (прочие -> 0).
Кэш: /tmp/opt2912/ruslit16k.npz. Параллельно по процессам."""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool

SRC = os.path.expanduser("~/Develop/rwkv-task-eval/corpus/raw/russian_literature/ruslit_corpus.jsonl")
VOCAB = int(sys.argv[2]) if len(sys.argv) > 2 else 16384
OUT = f"/tmp/opt2912/ruslit{VOCAB // 1024}k.npz"
MAX_CHARS = int(sys.argv[1]) if len(sys.argv) > 1 else 120_000_000

_tok = None
def enc(text):
    global _tok
    if _tok is None:
        import rwkv_metal as rk
        _tok = rk.WorldTokenizer()
    return np.array(_tok.encode(text.strip() + "\n\n"), dtype=np.uint16)

if __name__ == "__main__":
    docs = [json.loads(l)["text"] for l in open(SRC, encoding="utf-8")]
    rng = np.random.default_rng(1234)
    order = rng.permutation(len(docs))
    docs = [docs[i] for i in order]
    n_val = len(docs) // 10
    val, train = docs[:n_val], docs[n_val:]
    def cap(ds, lim):
        out, n = [], 0
        for d in ds:
            if n >= lim: break
            d = d[: lim - n]; out.append(d); n += len(d)
        return out
    train = cap(train, MAX_CHARS); val = cap(val, MAX_CHARS // 10)
    # длинные произведения режем на куски, чтобы процессы загружались ровно
    def pieces(ds, size=2_000_000):
        return [d[i:i + size] for d in ds for i in range(0, len(d), size)]
    t0 = time.time()
    with Pool(8) as pool:
        tr = np.concatenate(pool.map(enc, pieces(train)))
        va = np.concatenate(pool.map(enc, pieces(val)))
    if VOCAB >= 65536:          # полный словарь World: id как есть
        tr16, va16 = tr, va
    else:
        cnt = np.bincount(tr, minlength=65536)
        top = np.argsort(-cnt)[: VOCAB - 1]
        remap = np.zeros(65536, dtype=np.uint16)
        remap[top] = np.arange(1, VOCAB, dtype=np.uint16)
        tr16, va16 = remap[tr], remap[va]
    np.savez(OUT, train=tr16, val=va16)
    print(f"произведений {len(train)}/{len(val)}, символов {sum(map(len,train))/1e6:.1f}M/{sum(map(len,val))/1e6:.1f}M, "
          f"токенов {len(tr)/1e6:.1f}M/{len(va)/1e6:.2f}M, вне словаря {np.mean(tr16==0):.4f}/{np.mean(va16==0):.4f}, "
          f"{time.time()-t0:.0f} с", flush=True)
