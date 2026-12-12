"""A/B: влияет ли rwkv7_x070.W_FP32 (затухание w в fp32 перед ядром WKV) на обучение.

Схема 2×2: обучаем LoRA (или состояние) с флагом выкл/вкл, каждую обученную модель
оцениваем на отложенных окнах с флагом выкл/вкл. Плюс база без обучения (обе оценки).
Несколько сидов (сид задаёт инициализацию адаптеров и порядок окон). Счёт —
лосс на каждом отложенном окне, в JSONL; сравнение — rwkv_metal.stats.paired.

Данные — текстовый файл: первые 80% на обучение, последние 20% — отложенные окна.

    python experiments/ab_wfp32_train.py --path ~/.../World-0.1B.pth --data calib.txt \
        --mode lora --seeds 0 1 2 --out /tmp/abw/lora.jsonl
"""
import argparse, json, os, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import rwkv_metal as rk
from rwkv_metal.model import rwkv7_x070 as X
from rwkv_metal.lora import LoRAConfig, finetune

# Плечи переключаются флагом W_FP32, а он действует только без W_IN_KERNEL (умолчание с 0.5.0).
X.W_IN_KERNEL = False

p = argparse.ArgumentParser()
p.add_argument("--path", required=True)
p.add_argument("--data", required=True)
p.add_argument("--dtype", default="bfloat16")
p.add_argument("--mode", default="lora", choices=["lora", "state"])
p.add_argument("--T", type=int, default=1024)
p.add_argument("--B", type=int, default=2)
p.add_argument("--steps", type=int, default=150)
p.add_argument("--lr", type=float, default=None)
p.add_argument("--rank", type=int, default=16)
p.add_argument("--n_eval", type=int, default=64)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--arms", nargs="+", default=["off", "on"])
p.add_argument("--out", required=True)
a = p.parse_args()
a.path, a.data = os.path.expanduser(a.path), os.path.expanduser(a.data)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

ids = np.array(rk.WorldTokenizer().encode(open(a.data, encoding="utf-8").read()), dtype=np.int32)
cut = int(len(ids) * 0.8)
tr, ho = ids[:cut], ids[cut:]
n_ho = min(a.n_eval, (len(ho) - 1) // a.T)
ev = [(mx.array(ho[i*a.T:(i+1)*a.T])[None], mx.array(ho[i*a.T+1:(i+1)*a.T+1])[None]) for i in range(n_ho)]
n_tr = (len(tr) - 1) // a.T
print(f"токенов: обучение {len(tr)} ({n_tr} окон T{a.T}), отложено {len(ho)} ({n_ho} окон)", flush=True)


def load():
    m, _ = rk.load_pretrained(a.path)
    m.set_dtype(getattr(mx, a.dtype))
    mx.eval(m.parameters())
    return m


def eval_windows(m, flag):
    X.W_FP32 = flag
    out = []
    for x, y in ev:
        lg = m(x).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, y, reduction="mean")
        out.append(ce.item())
    return out


def emit(rec):
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


def batches(seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_tr)
    res = []
    for s in range(a.steps):
        idx = [order[(s * a.B + j) % n_tr] for j in range(a.B)]
        x = np.stack([tr[i*a.T:(i+1)*a.T] for i in idx])
        y = np.stack([tr[i*a.T+1:(i+1)*a.T+1] for i in idx])
        res.append((mx.array(x), mx.array(y)))
    return res


# база
m = load()
for ev_flag in (False, True):
    sc = eval_windows(m, ev_flag)
    emit({"arm": "base", "seed": -1, "train_flag": None, "eval_flag": ev_flag, "scores": sc,
          "mean": float(np.mean(sc))})
    print(f"база, eval W_FP32={ev_flag}: {np.mean(sc):.5f}", flush=True)
del m

for seed in a.seeds:
    for arm in a.arms:
        flag = arm == "on"
        mx.random.seed(seed)
        m = load()
        X.W_FP32 = flag
        t0 = time.time()
        if a.mode == "lora":
            m, _ = rk.add_lora(m, rank=a.rank, alpha=2.0 * a.rank)
            cfg = LoRAConfig(lr=a.lr or 1e-4, max_steps=a.steps, log_every=50,
                             adapter_path=f"/tmp/abw_{a.mode}_{arm}_{seed}.safetensors")
            res = finetune(m, batches(seed), cfg)
        else:
            from rwkv_metal.lora import StateTuneConfig, state_tune
            cfg = StateTuneConfig(lr=a.lr or 3e-4, max_steps=a.steps, log_every=50,
                                  state_path=f"/tmp/abw_{a.mode}_{arm}_{seed}.safetensors")
            res = state_tune(m, batches(seed), cfg)
        dt = time.time() - t0
        X.W_FP32 = flag
        for ev_flag in (False, True):
            sc = eval_windows(m, ev_flag)
            emit({"arm": arm, "seed": seed, "train_flag": flag, "eval_flag": ev_flag, "scores": sc,
                  "mean": float(np.mean(sc)), "final_train_loss": (res or {}).get("final_loss"),
                  "train_secs": dt, "steps": a.steps})
            print(f"сид {seed} обучение W_FP32={flag} ({dt:.0f} с), eval W_FP32={ev_flag}: "
                  f"{np.mean(sc):.5f}", flush=True)
        del m
        mx.clear_cache()
print("ГОТОВО", flush=True)
