#!/usr/bin/env python3
"""Accuracy against energy for the probe and the fixed token limit, from the four device runs (A-D) on the 299 held-out questions.
For each token-limit run, the probe's accuracy at the same energy is interpolated linearly between its neighbouring device points
(runs B and A for the limit of 250; run A and the no-stopping average for 300, 350, 400). The paired gap is bootstrapped over questions.
  python3 src/analysis/revision_curves.py --dir runs --out fig_energy_accuracy"""
import argparse, bisect, json, sys, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="."); ap.add_argument("--out", default="fig_energy_accuracy")
ap.add_argument("--boot", type=int, default=10000); a = ap.parse_args()
sys.path.insert(0, "src/common"); from correctness import is_correct
Q = {j["id"]: j for j in map(json.loads, open("data/qa_v2_heldout300.jsonl"))}
def load(run):
    P = np.loadtxt(f"{a.dir}/run{run}_power.csv", delimiter=",", skiprows=1); ts, ws = P[:, 0].tolist(), P[:, 1].tolist()
    def joules(t0, t1):
        i = max(bisect.bisect_right(ts, t0) - 1, 0); tot = 0.0
        for k in range(i, len(ts) - 1):
            x, y = ts[k], ts[k+1]
            if x >= t1: break
            if y <= t0 or y - x > 5: continue
            lo, hi = max(x, t0), min(y, t1)
            if hi <= lo: continue
            wa = ws[k] + (ws[k+1]-ws[k])*(lo-x)/(y-x); wb = ws[k] + (ws[k+1]-ws[k])*(hi-x)/(y-x); tot += .5*(wa+wb)*(hi-lo)
        return tot
    R = {}
    for l in open(f"{a.dir}/run{run}_runs.jsonl"):
        r = json.loads(l)
        if r["id"] in Q: R.setdefault(r["mode"], {})[r["id"]] = (float(is_correct(r["text"], Q[r["id"]]["answers"], Q[r["id"]].get("match_mode", "any"))), joules(r["t_start"], r["t_end"]))
    return R
runs = {k: load(k) for k in "ABCD"}
ids = sorted(Q); n = len(ids)
def arr(R, mode): return np.array([R[mode][i][0] for i in ids]), np.array([R[mode][i][1] for i in ids])
pts = {  # name -> (acc array, energy array)
 "full": tuple((x + y) / 2 for x, y in zip(arr(runs["A"], "full"), arr(runs["D"], "full"))),   # average of the two no-stopping runs
 "pA": arr(runs["A"], "controller"), "pB": arr(runs["B"], "controller"), "pC": arr(runs["C"], "controller"), "pD": arr(runs["D"], "controller"),
 "cA": arr(runs["A"], "cap"), "cB": arr(runs["B"], "cap"), "cC": arr(runs["C"], "cap"), "cD": arr(runs["D"], "cap")}
# probe line anchors in energy order: pC/pD (0.99), pB (0.995), pA (0.999), full
def mean(p, ix): return p[0][ix].mean(), p[1][ix].mean()
def interp(x, x0, y0, x1, y1): return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
def gaps(ix):
    f, a_, b_, c_, d_ = (mean(pts[k], ix) for k in ("full", "pA", "pB", "pC", "pD"))
    pc = ((c_[0] + d_[0]) / 2, (c_[1] + d_[1]) / 2)   # the two 0.99 runs, averaged
    out = {}
    for name, cap_key, (lo, hi) in (("limit 250 (run D)", "cD", (b_, a_)), ("limit 300 (run C)", "cC", (a_, f)), ("limit 350 (run B)", "cB", (a_, f)), ("limit 400 (run A)", "cA", (a_, f))):
        ca, ce = mean(pts[cap_key], ix); pa = interp(ce, lo[1], lo[0], hi[1], hi[0])
        out[name] = (ce, 100 * (pa - ca))   # probe accuracy at the same energy minus limit accuracy, in points
    return out
full_ix = np.arange(n); g0 = gaps(full_ix); rng = np.random.default_rng(1); B = [gaps(rng.integers(0, n, n)) for _ in range(a.boot)]
print("probe accuracy at equal energy minus token-limit accuracy (points; 95% CI over questions)")
for k in g0:
    v = np.array([b[k][1] for b in B]); print(f"  {k}: energy {g0[k][0]:.1f} J: {g0[k][1]:+.2f} ({np.percentile(v,2.5):+.2f} to {np.percentile(v,97.5):+.2f})")
print("\npoints (accuracy %, J per question):")
for k, p in pts.items(): print(f"  {k}: {100*p[0].mean():.1f}%, {p[1].mean():.1f} J")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Liberation Serif"
fig, ax = plt.subplots(figsize=(5.4, 4.0))
fe, fa = pts["full"][1].mean(), 100*pts["full"][0].mean()
P = [("pC", "pD")]; pe = [(pts["pC"][1].mean()+pts["pD"][1].mean())/2, pts["pB"][1].mean(), pts["pA"][1].mean(), fe]
pa = [100*(pts["pC"][0].mean()+pts["pD"][0].mean())/2, 100*pts["pB"][0].mean(), 100*pts["pA"][0].mean(), fa]
ce = [pts[k][1].mean() for k in ("cD", "cC", "cB", "cA")] + [fe]; ca = [100*pts[k][0].mean() for k in ("cD", "cC", "cB", "cA")] + [fa]
ax.plot(ce, ca, "-s", color="#eb6834", lw=2, ms=6, label="Token limit (250, 300, 350, 400)")
ax.plot(pe, pa, "-o", color="#2a78d6", lw=2, ms=6, label="Probe (0.99, 0.995, 0.999)")
ax.plot([fe], [fa], "D", color="#444", ms=7, label="No stopping"); 
ax.set_xlabel("Energy per question (J)"); ax.set_ylabel("Accuracy (%)"); ax.grid(alpha=.25); ax.legend(frameon=False, loc="lower right")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(a.out + ".pdf"); fig.savefig(a.out + ".png", dpi=160)
