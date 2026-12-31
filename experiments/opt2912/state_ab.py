"""A/B типов в state-tuning (01.01): нынешнее умолчание (cast_wkv_output=True -- весь поток в типе модели),
fp32-поток (cast_wkv_output=False) и гибрид (поток fp32, ветви в типе модели: cast + RESID_FP32).

python state_ab.py MODEL ARM SEED --out OUT.jsonl [--steps 200 --T 512]
  MODEL: p04 (0.4B .pth, bf16 -- поток bf16) | q15 (1.5B .rwkvq, параметры fp16 -- поток fp16)
  ARM:   cast | fp32 | hyb
Данные -- как real_ab.py (120 произведений -- обучение, 40 -- отложенные 8 окон по 512); порядок окон -- от сида.
Отложенный лосс со своим состоянием -- дважды: с типами плеча и с умолчаниями инференса (fp32-поток)."""
import argparse, json, os, time, importlib
import numpy as np
import mlx.core as mx
import rwkv_metal as rk
from rwkv_metal.lora import StateTuneConfig, state_tune, load_rwkvq_model
X = importlib.import_module("rwkv_metal.model.rwkv7_x070")

p = argparse.ArgumentParser()
p.add_argument("model"); p.add_argument("arm"); p.add_argument("seed", type=int)
p.add_argument("--out", required=True); p.add_argument("--steps", type=int, default=200)
p.add_argument("--T", type=int, default=512)
a = p.parse_args()
z = np.load("/tmp/opt2912/real/ruslit_world.npz"); TR, EV = z["tr"], z["ev"]
ev_rng = np.random.default_rng(99)
def window(src, B, T, r):
    off = r.integers(0, len(src) - T - 1, size=B)
    xy = np.stack([src[o:o + T + 1] for o in off]); return mx.array(xy[:, :-1]), mx.array(xy[:, 1:])
EVAL = [window(EV, 2, 512, ev_rng) for _ in range(4)]

def heldout(model):
    ls = []
    for x, y in EVAL:
        l = model.loss(x, y).astype(mx.float32); mx.eval(l); ls.append(l.item())
    return float(np.mean(ls))

if a.model == "p04":
    model, _ = rk.load_pretrained(os.path.expanduser("~/Develop/WKV-kvant/rwkv7-g1d-0.4b-20260210-ctx8192.pth"), verbose=False)
else:
    model = load_rwkvq_model(os.path.expanduser("~/Develop/tests/rwkv7-g1l-1.5b-ctx34304.rwkvq"), rank=0, verbose=False)[0]
ev0 = heldout(model)
rng = np.random.default_rng(1000 + a.seed)
def batches():
    while True:
        yield window(TR, 1, a.T, rng)

cast = a.arm in ("cast", "hyb")
saved = X.RESID_FP32
X.RESID_FP32 = a.arm == "hyb"
losses, stamps = [], []
t0 = time.perf_counter()
try:
    state_tune(model, batches(), StateTuneConfig(max_steps=a.steps, log_every=0, cast_wkv_output=cast,
               state_path=f"/tmp/opt2912/real/state_{a.model}_{a.arm}_{a.seed}.safetensors"),
               on_step=lambda s, l, pk: (losses.append(float(l)), stamps.append(time.perf_counter())))
    # отложенный с типами плеча
    sc, sr = X.CAST_WKV_OUTPUT, X.RESID_FP32
    X.CAST_WKV_OUTPUT = cast
    ev_own = heldout(model)
    X.CAST_WKV_OUTPUT = sc
finally:
    X.RESID_FP32 = saved
ev_inf = heldout(model)            # умолчания инференса: fp32-поток
dts = np.diff([t0] + stamps)
rec = dict(model=a.model, arm=a.arm, seed=a.seed, steps=a.steps, T=a.T, heldout_before=ev0,
           heldout_own=ev_own, heldout_infer=ev_inf, step_ms=float(1000 * np.median(dts[3:])),
           first=losses[0], last20=float(np.mean(losses[-20:])), losses=losses,
           nonfinite=int(sum(not np.isfinite(l) for l in losses)))
open(a.out, "a").write(json.dumps(rec) + "\n")
print("STATE " + json.dumps({k: v for k, v in rec.items() if k != "losses"}), flush=True)
