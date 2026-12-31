"""Сводка по сидам для 24x256 1500 шагов: все JSONL ab_matrix (own=true), плечо x сид.
Шум траектории -- на уровне сида, поэтому разность к v3 считается ПО СИДАМ (среднее +- с.к.о.
среднего, t-интервал 95 %), только по сидам, где есть и плечо, и v3."""
import json, sys, glob, math
import numpy as np
files = sys.argv[1:] or ["/tmp/opt2912/ab_rste.jsonl", "/tmp/opt2912/ab_24x256.jsonl", "/tmp/opt2912/ab_seeds.jsonl"]
R = {}
for f in files:
    for f_ in glob.glob(f):
        for l in open(f_):
            r = json.loads(l)
            if r.get("kind") == "final" and r.get("own") and r.get("steps") == 1500 and r["L"] == 24:
                R[(r["arm"], r["seed"])] = r["mean"]       # поздний файл перекрывает ранний
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45}
arms = ["v3", "base", "rste", "rbwd", "rboth", "new", "hyb"]
names = {"v3": "v3 (контроль)", "base": "прежнее ядро", "rste": "поток: значение", "rbwd": "поток: градиент",
         "rboth": "поток: оба", "new": "чистый bf16", "hyb": "гибрид"}
for a in arms:
    seeds = sorted(s for (a_, s) in R if a_ == a)
    if not seeds: continue
    vals = [R[(a, s)] for s in seeds]
    line = f"{names[a]:18s} сиды {seeds}: " + " ".join(f"{v:.4f}" for v in vals) + f"  среднее {np.mean(vals):.4f}"
    if a != "v3":
        d = [R[(a, s)] - R[("v3", s)] for s in seeds if ("v3", s) in R]
        if len(d) >= 2:
            m, se = np.mean(d), np.std(d, ddof=1) / math.sqrt(len(d)); t = T95.get(len(d) - 1, 2.0)
            line += f" | к v3 по {len(d)} сидам: {m:+.4f} [{m - t*se:+.4f}; {m + t*se:+.4f}]{'  ЗНАЧИМО' if abs(m) > t*se else ''}; по сидам " + " ".join(f"{x:+.4f}" for x in d)
    print(line)
v = [R[("v3", s)] for s in sorted(s for (a_, s) in R if a_ == "v3")]
if len(v) > 1: print(f"разброс v3 между сидами (с.к.о.): {np.std(v, ddof=1):.4f}")
