#!/usr/bin/env python3
"""Energy and accuracy of one revision run (modes full / controller / cap) on the 299 held-out questions,
overall and split by question type. Energy = power integrated over [t_start, t_end] (as in analyze_runs.py).
  python3 src/analysis/analyze_revision_runs.py --runs runA_runs.jsonl --power runA_power.csv --label A"""
import argparse, bisect, json, sys
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True); ap.add_argument("--power", required=True); ap.add_argument("--label", default="")
ap.add_argument("--data", default="data/qa_v2_heldout300.jsonl"); ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--json", default="")
a = ap.parse_args()
sys.path.insert(0, "src/common"); from correctness import is_correct
Q = {j["id"]: j for j in map(json.loads, open(a.data))}
runs = [json.loads(l) for l in open(a.runs)]
dropped = sorted({r["id"] for r in runs if r["id"] not in Q}); runs = [r for r in runs if r["id"] in Q]
P = np.loadtxt(a.power, delimiter=",", skiprows=1); ts, ws = P[:, 0].tolist(), P[:, 1].tolist()
def joules(t0, t1, max_gap=5.0):
    if not (ts[0] <= t0 and t1 <= ts[-1]): return float("nan")
    i = max(bisect.bisect_right(ts, t0) - 1, 0); tot = 0.0
    for k in range(i, len(ts) - 1):
        x, y = ts[k], ts[k + 1]
        if x >= t1: break
        if y <= t0 or y - x > max_gap: continue
        lo, hi = max(x, t0), min(y, t1)
        if hi <= lo: continue
        wa = ws[k] + (ws[k+1]-ws[k])*(lo-x)/(y-x); wb = ws[k] + (ws[k+1]-ws[k])*(hi-x)/(y-x); tot += 0.5*(wa+wb)*(hi-lo)
    return tot
R = {}
for r in runs:
    q = Q[r["id"]]
    R.setdefault(r["mode"], {})[r["id"]] = dict(ok=bool(is_correct(r["text"], q["answers"], q.get("match_mode", "any"))),
        E=joules(r["t_start"], r["t_end"]), tok=r["n_tokens"], early=r["stopped_early_by_probe"], type=q["type"], reason=r["end_reason"], lat=r["wall_seconds"])
common = sorted(set.intersection(*[set(v) for v in R.values()])); common = [i for i in common if all(np.isfinite(R[m][i]["E"]) for m in R)]
print(f"run {a.label}: {len(common)} questions in all modes; extra questions in the file not in the 299-set: {len(dropped)}")
modes = [m for m in ("full", "controller", "cap") if m in R]
rng = np.random.default_rng(1); out = {}
def table(ids, name):
    print(f"\n== {name}: {len(ids)} questions ==")
    print(f"{'mode':<11}{'acc %':>7}{'J/question':>12}{'tokens':>8}{'stopped %':>11}")
    arr = {}
    for m in modes:
        d = [R[m][i] for i in ids]; E = np.array([x["E"] for x in d]); ok = np.array([x["ok"] for x in d], float)
        arr[m] = (E, ok)
        stopped = np.mean([x["early"] if m == "controller" else x["reason"] == "cap" for x in d]) * 100 if m != "full" else 0
        print(f"{m:<11}{ok.mean()*100:7.1f}{E.mean():12.1f}{np.mean([x['tok'] for x in d]):8.0f}{stopped:11.1f}")
        out[(name, m)] = dict(acc=ok.mean()*100, J=E.mean(), tok=float(np.mean([x['tok'] for x in d])), stopped=float(stopped), n=len(ids))
    n = len(ids); ix = rng.integers(0, n, size=(a.boot, n))
    def cmp(m1, m0):
        E1, o1 = arr[m1]; E0, o0 = arr[m0]; da = o1 - o0
        ci_a = np.percentile(da[ix].mean(1), [2.5, 97.5]); r_ = E1[ix].sum(1) / E0[ix].sum(1); ci_e = np.percentile(r_, [2.5, 97.5])
        print(f"  {m1} vs {m0}: accuracy {da.mean()*100:+.1f} pp ({ci_a[0]*100:+.1f}..{ci_a[1]*100:+.1f}); energy ratio {E1.sum()/E0.sum():.3f} ({ci_e[0]:.3f}..{ci_e[1]:.3f})")
        out[(name, m1 + "_vs_" + m0)] = dict(dacc=da.mean()*100, dacc_lo=ci_a[0]*100, dacc_hi=ci_a[1]*100, ratio=E1.sum()/E0.sum(), r_lo=ci_e[0], r_hi=ci_e[1])
    for m in modes:
        if m != "full" and "full" in arr: cmp(m, "full")
    if "controller" in arr and "cap" in arr: cmp("controller", "cap")
table(common, "all")
for t in ("factual", "explain"): table([i for i in common if Q[i]["type"] == t], t)
if a.json: json.dump({f"{k[0]}|{k[1]}": v for k, v in out.items()}, open(a.json, "w"), indent=1, default=float)
