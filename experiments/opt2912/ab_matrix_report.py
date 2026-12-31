"""Сводка ab_matrix JSONL: по каждой форме -- val по сидам, разность new - base (бутстрэп по окнам,
счёт окна -- среднее по сидам), время обучения, NaN."""
import json, sys, glob
import numpy as np
from rwkv_metal.stats.paired import paired_bootstrap
for path in sorted(sum((glob.glob(g) for g in sys.argv[1:]), [])):
    R = {}
    for l in open(path):
        r = json.loads(l)
        if r.get("kind") == "final" and r["own"]:
            R[(r["arm"], r["seed"])] = r
    ref = "base" if any(k[0] == "base" for k in R) else "v3"
    cmp_ = "new" if any(k[0] == "new" for k in R) else "hyb"
    seeds = sorted({s for arm, s in R if ((ref, s) in R and (cmp_, s) in R)})
    if not seeds:
        print(path, "-- нет полных пар"); continue
    r0 = R[(ref, seeds[0])]
    if ref == "v3":
        M = lambda arm: np.array([R[(arm, s)]["scores"] for s in seeds])
        iv = paired_bootstrap(M("hyb"), M("v3"))
        t = {a_: np.mean([R[(a_, s)]["train_secs"] for s in seeds]) for a_ in ("v3", "hyb")}
        print(f"L{r0['L']}xD{r0['D']} V{r0['V']} шагов {r0['steps']}: сиды {seeds}")
        print(f"  v3 {' '.join(f'{x:.4f}' for x in M('v3').mean(1))} | hyb {' '.join(f'{x:.4f}' for x in M('hyb').mean(1))}")
        print(f"  hyb - v3: {iv}{'  ЗНАЧИМО' if iv.significant else ''}; поштучно по сидам: "
              f"{' '.join(f'{d:+.4f}' for d in M('hyb').mean(1) - M('v3').mean(1))}; время {t['v3']:.0f} -> {t['hyb']:.0f} с; "
              f"NaN {sum(R[k]['nonfinite'] for k in R)}")
        mids = [json.loads(l) for l in open(path) if '"val_mid"' in l]
        for st in sorted({m['step'] for m in mids}):
            row = {a_: np.mean([m['val'] for m in mids if m['step'] == st and m['arm'] == a_]) for a_ in ("v3", "hyb")}
            print(f"    шаг {st}: v3 {row['v3']:.4f} hyb {row['hyb']:.4f} (hyb - v3 {row['hyb'] - row['v3']:+.4f})")
        continue
    M = lambda arm: np.array([R[(arm, s)]["scores"] for s in seeds])
    iv = paired_bootstrap(M("new"), M("base"))
    hseeds = [s for s in seeds if ("hyb", s) in R]
    if hseeds:
        Mh = lambda arm: np.array([R[(arm, s)]["scores"] for s in hseeds])
        ih = paired_bootstrap(Mh("hyb"), Mh("base"))
        th = np.mean([R[("hyb", s)]["train_secs"] for s in hseeds])
        print(f"  hyb {' '.join(f'{x:.4f}' for x in Mh('hyb').mean(1))}; hyb - base: {ih}{'  ЗНАЧИМО' if ih.significant else ''}; "
              f"время hyb {th:.0f} с; hyb - new: {paired_bootstrap(Mh('hyb'), Mh('new'))}")
    tb = np.mean([R[("base", s)]["train_secs"] for s in seeds]); tn = np.mean([R[("new", s)]["train_secs"] for s in seeds])
    sd = [abs(M(a)[i].mean() - M(a)[j].mean()) for a in ("base", "new") for i in range(len(seeds)) for j in range(i + 1, len(seeds))]
    print(f"L{r0['L']}xD{r0['D']} V{r0['V']} T{r0['T']} B{r0['B']}: сиды {seeds}")
    print(f"  base {' '.join(f'{x:.4f}' for x in M('base').mean(1))} | new {' '.join(f'{x:.4f}' for x in M('new').mean(1))}")
    print(f"  new - base: {iv}{'  ЗНАЧИМО' if iv.significant else ''}; шум сида {max(sd) if sd else float('nan'):.4f}; "
          f"время {tb:.0f} -> {tn:.0f} с ({tb/tn:.2f}x); NaN {sum(R[k]['nonfinite'] for k in R)}")
