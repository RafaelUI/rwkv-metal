"""Сводка A/B качества (ab_quality.jsonl): попарный бутстрэп по окнам, счёт окна -- среднее по сидам.
Оценка каждой модели -- в режиме её собственного обучения (base/v3: cast 0, new: cast 1) и
перекрёстно. Плюс разброс между сидами (сколько стоит один сид) -- масштаб шума."""
import json, sys
import numpy as np
from rwkv_metal.stats.paired import paired_bootstrap

path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/opt2912/ab_quality.jsonl"
R = {}
for l in open(path):
    r = json.loads(l)
    if r["kind"] == "final":
        R[(r["arm"], r["seed"], r["eval_cast"])] = r
seeds = sorted({s for _, s, _ in R})
arms = [a for a in ("base", "v3", "new") if all((a, s, False) in R for s in seeds)]
own = {"base": False, "v3": False, "new": True}
def M(arm, cast):
    return np.array([R[(arm, s, cast)]["scores"] for s in seeds])
print(f"сидов {len(seeds)} {seeds}, окон {M(arms[0], False).shape[1]}")
for a in arms:
    m = M(a, own[a]).mean(axis=1)
    secs = np.mean([R[(a, s, own[a])]["train_secs"] for s in seeds])
    print(f"  {a:5s} val (свой режим) по сидам: {' '.join(f'{x:.5f}' for x in m)}  среднее {m.mean():.5f}  "
          f"обучение {secs:.0f} с")
print("разность a - b (нат на токен), 95% интервал:")
for a, b in (("v3", "base"), ("new", "base"), ("new", "v3")):
    if a in arms and b in arms:
        iv = paired_bootstrap(M(a, own[a]), M(b, own[b]))
        print(f"  {a} - {b}: {iv}{'  ЗНАЧИМО' if iv.significant else ''}")
if "new" in arms:
    iv = paired_bootstrap(M("new", False), M("new", True))
    print(f"  модель new, eval fp32-поток - bf16-поток: {iv}")
    iv = paired_bootstrap(M("base", True), M("base", False))
    print(f"  модель base, eval bf16-поток - fp32-поток: {iv}")
# масштаб шума: разность двух сидов одного плеча
if len(seeds) >= 2:
    d = [abs(M(a, own[a])[i].mean() - M(a, own[a])[j].mean()) for a in arms
         for i in range(len(seeds)) for j in range(i + 1, len(seeds))]
    print(f"шум сида: |разность средних двух сидов одного плеча| медиана {np.median(d):.5f}, макс {max(d):.5f}")
