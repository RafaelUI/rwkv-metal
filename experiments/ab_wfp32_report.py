"""Сводка A/B точности w (ab_wfp32_train.py / ab_wfp32_pretrain.py): парный бутстрэп
по отложенным окнам, счёт окна -- среднее по сидам (stats/paired, units=items).

    python experiments/ab_wfp32_report.py /tmp/abw/lora.jsonl [/tmp/abw/pt.jsonl]
Разность -- лосс A минус лосс B (отрицательная -- A лучше).
"""
import json, sys
from collections import defaultdict
import numpy as np
from rwkv_metal.stats.paired import paired_bootstrap


def load(path):
    recs = [json.loads(l) for l in open(path)]
    arms = defaultdict(dict)   # (T, плечо обучения, флаг оценки) -> {сид: scores}
    for r in recs:
        tr = r.get("arm")
        ev = r.get("eval_flag", r.get("eval_in_kernel"))
        T = r.get("T", 0)
        arms[(T, tr, bool(ev))][r["seed"]] = r["scores"]
    return arms


def mat(d):
    seeds = sorted(d)
    return np.array([d[s] for s in seeds]), seeds


for path in sys.argv[1:]:
    arms = load(path)
    Ts = sorted({k[0] for k in arms})
    trains = sorted({k[1] for k in arms if k[1] != "base"})
    print(f"\n== {path}")
    for T in Ts:
        on = [t for t in trains if t != "off"]
        if not on or "off" not in trains:
            continue
        on = on[0]
        A = {(tr, ev): mat(arms[(T, tr, ev)]) for tr in trains for ev in (False, True) if (T, tr, ev) in arms}
        for (tr, ev), (m, seeds) in sorted(A.items()):
            print(f"T{T} обучение {tr:3s} оценка {'fp32 w' if ev else 'округл.'}: {m.mean():.5f} "
                  f"(сиды {seeds}: {', '.join(f'{x:.5f}' for x in m.mean(axis=1))})")
        pairs = [((on, True), ("off", False), "совпадающие условия: обучение и оценка с fp32 w против прежнего"),
                 (("off", True), ("off", False), "обучено как сейчас: оценка с fp32 w против округлённой"),
                 ((on, False), (on, True), "обучено с fp32 w: оценка с округлённой против fp32"),
                 ((on, False), ("off", False), "оценка как сейчас: обучение с fp32 w против прежнего")]
        for a, b, label in pairs:
            ma, sa = A[a]; mb, sb = A[b]
            assert sa == sb
            iv = paired_bootstrap(ma, mb)
            print(f"  {label}: {iv.mean:+.5f} [{iv.lo:+.5f}; {iv.hi:+.5f}]{'  *' if iv.significant else ''}")
        if (T, "base", False) in arms:
            for ev in (False, True):
                base = np.array(arms[(T, "base", ev)][-1])
                print(f"  база, оценка {'fp32 w' if ev else 'округл.'}: {base.mean():.5f}")
