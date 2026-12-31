"""Реальные сценарии дообучения через публичный API, плечо ядра WKV -- из окружения (WKV_V3=1/0).

python real_ab.py SCENARIO --out OUT.jsonl [--steps N]
Сценарии:
  lora04       0.4B .pth, LoRA r16 на всех слоях, T512 B2 (последовательный обратный проход, умолчание)
  lora04_ckpt  то же, sequential_backward=False, grad_checkpoint=True (обычный autograd)
  qlora04_q4   0.4B .pth, база в 4 бита MLX (quantize_base=4), LoRA на верхней половине
  qlora15      1.5B .rwkvq (load_rwkvq_model), LoRA r16 на верхней половине, T512 B1
  top04        0.4B .pth, обучаются верхние 4 блока целиком (prepare_top_layers), lr 1e-5
  state15      1.5B .rwkvq rank=0, state_tune (умолчания StateTuneConfig), T512 B1
  long04       0.4B LoRA, T4096 B1, t_chunk=512
  pack04       0.4B LoRA, упаковка документов pack_documents(T=1024)
Пишет: лоссы по шагам, медиану времени шага (без 3 первых), отложенный лосс до/после,
для LoRA -- круговой тест save_lora/load_lora (лосс свежей модели с загруженными адаптерами)."""
import argparse, json, os, sys, time, statistics, importlib
import numpy as np
import mlx.core as mx
import rwkv_metal as rk
from rwkv_metal.lora import (LoRAConfig, finetune, save_lora, load_lora, load_rwkvq_model,
                             prepare_top_layers, StateTuneConfig, state_tune)
from rwkv_metal.pretrain.packing import pack_documents
CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")

P04 = os.path.expanduser("~/Develop/WKV-kvant/rwkv7-g1d-0.4b-20260210-ctx8192.pth")
Q15 = os.path.expanduser("~/Develop/tests/rwkv7-g1l-1.5b-ctx34304.rwkvq")
CORPUS = os.path.expanduser("~/Develop/rwkv-task-eval/corpus/raw/russian_literature/ruslit_corpus.jsonl")
OUTDIR = "/tmp/opt2912/real"

p = argparse.ArgumentParser()
p.add_argument("scenario"); p.add_argument("--out", required=True); p.add_argument("--steps", type=int, default=0)
p.add_argument("--lr", type=float, default=0); p.add_argument("--warmup", type=int, default=-1)
p.add_argument("--freeze_ln_out", action="store_true"); p.add_argument("--tag", default="")
a = p.parse_args()
S = a.scenario
arm = "v3" if CK.V3 else "v2"
T = {"long04": 4096, "pack04": 1024}.get(S, 512)
B = 1 if S in ("qlora15", "state15", "long04") else 2
steps = a.steps or {"long04": 12, "qlora15": 30, "state15": 30}.get(S, 40)

# ── данные: произведения 0..N-41 -- обучение, последние 40 -- отложенные ─────────
tok = rk.WorldTokenizer()
works = [json.loads(l)["text"] for l in open(CORPUS, encoding="utf-8")]
cache = "/tmp/opt2912/real/ruslit_world.npz"
if os.path.exists(cache):
    z = np.load(cache); TR, EV = z["tr"], z["ev"]
    docs_tok = None
else:
    TR = np.array(tok.encode("\n\n".join(works[:120])), dtype=np.int32)       # ~ несколько млн символов
    EV = np.array(tok.encode("\n\n".join(works[-40:])), dtype=np.int32)
    np.savez(cache, tr=TR, ev=EV)
rng = np.random.default_rng(1234)                       # одинаковые батчи у обоих плеч


def window_batch(src, B, T, r):
    off = r.integers(0, len(src) - T - 1, size=B)
    xy = np.stack([src[o:o + T + 1] for o in off])
    return mx.array(xy[:, :-1]), mx.array(xy[:, 1:])


ev_rng = np.random.default_rng(99)
EVAL = [window_batch(EV, 2, 512, ev_rng) for _ in range(4)]   # 8 окон по 512


def heldout(model):
    ls = []
    for x, y in EVAL:
        l = model.loss(x, y).astype(mx.float32); mx.eval(l); ls.append(l.item())
    return float(np.mean(ls))


def batches():
    if S == "pack04":
        r = np.random.default_rng(7)
        while True:      # документы -- куски текста случайной длины 64..700 токенов
            docs = []
            for _ in range(10):     # <= 5000 токенов на 8 строк по 1024 -- влезает всегда
                n = int(r.integers(64, 500)); o = int(r.integers(0, len(TR) - n - 1))
                docs.append(TR[o:o + n].tolist())
            yield pack_documents(docs, T=T, rows=8)
    while True:
        yield window_batch(TR, B, T, rng)


# ── модель ────────────────────────────────────────────────────────────────────
t_load = time.perf_counter()
if S in ("qlora15", "state15"):
    man_L = 24
    if S == "qlora15":
        model, cfg, info = load_rwkvq_model(Q15, rank=16, alpha=32.0, layers=range(12, 24), verbose=False)
    else:
        model, cfg, info = load_rwkvq_model(Q15, rank=0, verbose=False)
else:
    model, cfg = rk.load_pretrained(P04, verbose=False) if "verbose" in rk.load_pretrained.__code__.co_varnames else rk.load_pretrained(P04)
    L = len(model.blocks)
    if S == "top04":
        info = {"trainable": prepare_top_layers(model, 4)}
        if a.freeze_ln_out:
            model.ln_out.freeze()
    elif S == "qlora04_q4":
        from rwkv_metal.lora import quantize_base_model
        quantize_base_model(model, bits=4)
        model, info = rk.add_lora(model, rank=16, alpha=32.0, quantize_base=4, layers=range(L // 2, L))
    else:
        model, info = rk.add_lora(model, rank=16, alpha=32.0)
load_s = time.perf_counter() - t_load
mx.random.seed(0)
ev0 = heldout(model)

losses, stamps = [], []
def on_step(step, loss, peak):
    stamps.append(time.perf_counter()); losses.append(float(loss))

t0 = time.perf_counter()
if S == "state15":
    res = state_tune(model, batches(), StateTuneConfig(max_steps=steps, log_every=0, warmup_steps=3,
                     state_path=f"{OUTDIR}/{S}_{arm}.state.safetensors"), on_step=on_step)
else:
    lc = dict(lr=1e-5 if S == "top04" else 1e-4, max_steps=steps, log_every=0, warmup_steps=3,
              adapter_path=f"{OUTDIR}/{S}_{arm}.lora.safetensors")
    if a.lr:
        lc["lr"] = a.lr
    if a.warmup >= 0:
        lc["warmup_steps"] = a.warmup
    if S == "lora04_ckpt":
        lc.update(sequential_backward=False, grad_checkpoint=True)
    if S == "long04":
        lc.update(t_chunk=512)
    res = finetune(model, batches(), LoRAConfig(**lc), on_step=on_step)
train_s = time.perf_counter() - t0
dts = np.diff([t0] + stamps)
ev1 = heldout(model)

# круговой тест адаптеров: свежая модель + load_lora -> тот же отложенный лосс
rt = None
if S in ("lora04", "pack04", "qlora15"):
    if S == "qlora15":
        m2 = load_rwkvq_model(Q15, rank=16, alpha=32.0, layers=range(12, 24), verbose=False)[0]
    else:
        m2 = rk.load_pretrained(P04)[0]; m2 = rk.add_lora(m2, rank=16, alpha=32.0)[0]
    load_lora(m2, f"{OUTDIR}/{S}_{arm}.lora.safetensors")
    rt = heldout(m2)
    del m2

nonfinite = sum(not np.isfinite(l) for l in losses)
rec = dict(scenario=S, tag=a.tag, lr=a.lr, warmup=a.warmup, freeze_ln_out=a.freeze_ln_out, arm=arm, T=T, B=B, steps=steps, load_s=round(load_s, 1), train_s=round(train_s, 1),
           step_ms=round(1000 * statistics.median(dts[3:]), 1), first=losses[0], last5=float(np.mean(losses[-5:])),
           losses=losses, heldout_before=ev0, heldout_after=ev1, roundtrip=rt, nonfinite=nonfinite,
           peak_mlx_gb=round(mx.get_peak_memory() / 1e9, 2))
with open(a.out, "a") as f:
    f.write(json.dumps(rec) + "\n")
print("REAL " + json.dumps({k: v for k, v in rec.items() if k != "losses"}), flush=True)
