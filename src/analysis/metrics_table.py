#!/usr/bin/env python3
"""Extra metrics from the four device runs (299 held-out questions): tokens per question, time per question, output speed over the
whole answer (tokens / time, including prompt processing and checks), energy per token, energy-delay product (mean energy x mean time).
  python3 src/analysis/metrics_table.py --dir experiments/r2_revision/raw --out experiments/r2_revision/results/metrics_table"""
import argparse, bisect, json, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="."); ap.add_argument("--out", default="metrics_table")
ap.add_argument("--data", default="data/qa_v2_heldout300.jsonl"); a = ap.parse_args()
Q = {j["id"] for j in map(json.loads, open(a.data))}
def load(L):
    P = np.loadtxt(f"{a.dir}/run{L}_power.csv", delimiter=",", skiprows=1); ts, ws = P[:, 0], P[:, 1]
    out = {}
    for l in open(f"{a.dir}/run{L}_runs.jsonl"):
        r = json.loads(l)
        if r["id"] not in Q: continue
        m = (ts >= r["t_start"]) & (ts <= r["t_end"]); x = np.r_[r["t_start"], ts[m], r["t_end"]]
        out.setdefault(r["mode"], []).append((r["n_tokens"], r["wall_seconds"], np.trapezoid(np.interp(x, ts, ws), x)))
    return {k: np.array(v) for k, v in out.items()}
runs = {L: load(L) for L in "ABCD"}
def row(v):
    tok, sec, J = v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean()
    return dict(tokens=tok, seconds=sec, tok_s=v[:, 0].sum() / v[:, 1].sum(), J_per_token=v[:, 2].sum() / v[:, 0].sum(), J=J, EDP=J * sec)
full = row(np.vstack([runs["A"]["full"], runs["D"]["full"]]))
rows = [("No stopping", full)]
for L, lev in zip("ABCD", ("98", "96", "94", "92")):
    rows.append((f"Learned stopper, {lev}% level", row(runs[L]["controller"])))
    rows.append((f"Token limit, {lev}% level", row(runs[L]["cap"])))
lines = [f"{'':<30}{'tokens/q':>9}{'s/q':>7}{'tok/s':>7}{'J/token':>9}{'J/q':>7}{'EDP J*s':>9}"]
for n, r in rows: lines.append(f"{n:<30}{r['tokens']:>9.0f}{r['seconds']:>7.1f}{r['tok_s']:>7.1f}{r['J_per_token']:>9.3f}{r['J']:>7.1f}{r['EDP']:>9.0f}")
open(a.out + ".txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
tex = ["\\begin{tabular}{lrrrrrr}", "\\toprule", "Method & Tokens/q & Time/q (s) & Tokens/s & J/token & J/q & EDP (J\\,s) \\\\", "\\midrule"]
for n, r in rows:
    tex.append(f"{n.replace('%', chr(92)+'%')} & {r['tokens']:.0f} & {r['seconds']:.1f} & {r['tok_s']:.1f} & {r['J_per_token']:.2f} & {r['J']:.1f} & {r['EDP']:.0f} \\\\")
tex += ["\\bottomrule", "\\end{tabular}"]; open(a.out + ".tex", "w").write("\n".join(tex) + "\n")
